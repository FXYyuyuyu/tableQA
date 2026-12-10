#!/usr/bin/env python3
"""e114(U2):e097 否定路由的**本地 8B 复跑** —— 与 e097 逐字同一套提示与两遍一致链,
只把生成后端从 DashScope API 换成本地 vLLM(127.0.0.1:8017,Qwen3-8B),用于消除配置 F 的 −0.44pp 来源差。

原 e097 说明:**历史链一致**的否定轮条件路由。

口径缺陷(用户指出):e096 生成否定轮时,历史用的是 **e096 自己前几轮的输出**;
而部署实际在前几轮提交的是**投票结果**。两者不同 ⇒ 拼接出来的系统在因果链上不自洽。
影响面实测:46 个否定轮中 **40 个不是首轮**(回溯不一致);
**24 轮(2.0%)位于某个否定轮之后**(前向不一致);26/46 的否定轮就是对话最后一轮。

修法(两遍,在线因果):
  Pass A 对每个否定轮,用**部署已提交的历史**(投票结果)生成否定感知 SQL
  Pass B 对位于否定轮之后的轮次,用**已被 Pass A 替换过的历史**重跑主通道,
         检查部署的提交是否会改变

这样路由后的系统在每一轮看到的历史 = 它自己此前提交的答案。
"""
import argparse, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals
from mtsql.planning.transition import classify_op
from t2sql import executor

NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
HINT = """This follow-up question contains a NEGATION or EXCLUSION ("not / never / without / except /
other than / no ..."). Note how the gold examples above express it: in this database family,
"the X that have no Y" is written with EXCEPT or NOT IN over two SELECTs — NOT with a JOIN.
A JOIN can only express "there exists a related row"; it cannot express "there is no related row".
Before writing the SQL, decide explicitly: is this asking for set difference (EXCEPT / NOT IN),
or a simple inequality on a column (!= / <>)? Then write the SQL."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', default='src/runs/e097_local')
    ap.add_argument('--commit', default='src/experiments/e081_contrastive/pred_B.sql',
                    help='部署已提交的 SQL(每行一轮);e140:改用确定性引擎下新池的提交结果')
    ap.add_argument('--base-url', default='http://127.0.0.1:8017/v1')
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--model', default='Qwen3-8B')   # e256:换基座模型
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    N = len(R)
    # 部署已提交的 SQL(config B:8 候选 + R1/R2 + 收空签名 + 列名多数票 + train 剪枝)
    COMMIT = [l.strip() for l in open(A.commit, encoding='utf-8') if l.strip()]
    assert len(COMMIT) == N, (len(COMMIT), N)
    ISNEG = [bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' ')) for r in R]
    byd = defaultdict(list)
    for q, r in enumerate(R): byd[str(r['dialog_id'])].append(q)
    for d in byd: byd[d].sort(key=lambda q: R[q]['turn_id'])
    ti = json.load(open('src/runs/_transition_index_sparc.json'))
    NEGEX = defaultdict(list)
    for op, items in ti.items():
        for it in items:
            if re.search(NEG, ' ' + re.sub(r'\s+', ' ', (it.get('cur_q') or '').lower()) + ' '):
                NEGEX[op].append(it)
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=A.out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = LLMClient(model=A.model, base_url=A.base_url, api_key='DUMMY', think=True, retries=4, backoff=4)
    _vm = {}
    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    fails = [0]

    def negblock(q):
        op = classify_op(q)
        pool = NEGEX.get(op) or [x for v in NEGEX.values() for x in v]
        ex = pool[:A.k]
        if not ex: return ''
        lines = ['Gold examples of NEGATION / EXCLUSION follow-ups (how the SQL expresses "not"):']
        for i, e in enumerate(ex, 1):
            lines.append(f'Example {i}:\n  Previous SQL: {e["prev_sql"]}\n'
                         f'  Follow-up question: {e["cur_q"]}\n  Correct SQL: {e["cur_sql"]}')
        return '\n'.join(lines) + '\n\n' + HINT + '\n\n'

    def gen(q, hist_sqls, use_neg):
        """hist_sqls = 该对话此前各轮**已提交**的 SQL 列表。"""
        r = R[q]; db = r['db_id']
        prev = [qq for qq in byd[str(r['dialog_id'])] if R[qq]['turn_id'] < r['turn_id']]
        inter = [{'utterance': R[qq]['question'], 'query': f'SQL: {s}'}
                 for qq, s in zip(sorted(prev), hist_sqls)] + [{'utterance': r['question']}]
        msgs = [dict(m) for m in pm.build(db, inter)]
        if use_neg:
            msgs[-1]['content'] = negblock(r['question']) + msgs[-1]['content']
        try:
            resp = llm.chat(msgs, max_tokens=4000, think=True)
        except Exception as e:
            fails[0] += 1; resp = ''
            if fails[0] <= 5: print(f'  本地服务调用失败: {type(e).__name__}: {str(e)[:130]}', flush=True)
        return snap(structured_postprocess(resp, VDB(db)), db) if resp else '', resp

    # ---- Pass A:否定轮,用部署已提交的历史 ----
    negq = [q for q in range(N) if ISNEG[q]]
    print(f'Pass A:{len(negq)} 个否定轮,历史 = 部署已提交的 SQL', flush=True)
    def passA(q):
        prev = [qq for qq in byd[str(R[q]['dialog_id'])] if R[qq]['turn_id'] < R[q]['turn_id']]
        return q, gen(q, [COMMIT[qq] for qq in sorted(prev)], True)
    resA = {}
    with ThreadPoolExecutor(max_workers=A.workers) as ex:
        for q, (sql, resp) in ex.map(passA, negq): resA[q] = (sql, resp)
    print(f'  完成 {len(resA)},失败 {fails[0]}', flush=True)
    # ---- Pass B:位于否定轮之后的轮次,用被替换过的历史重跑主通道 ----
    COMMIT2 = list(COMMIT)
    for q, (s, _) in resA.items():
        if s: COMMIT2[q] = s
    downq = []
    for d, v in byd.items():
        hit = False
        for q in v:
            if hit: downq.append(q)
            if ISNEG[q]: hit = True
    print(f'Pass B:{len(downq)} 个下游轮,历史 = 已替换否定轮后的提交链', flush=True)
    def passB(q):
        prev = [qq for qq in byd[str(R[q]['dialog_id'])] if R[qq]['turn_id'] < R[q]['turn_id']]
        return q, gen(q, [COMMIT2[qq] for qq in sorted(prev)], ISNEG[q])
    resB = {}
    with ThreadPoolExecutor(max_workers=A.workers) as ex:
        for q, (sql, resp) in ex.map(passB, downq): resB[q] = (sql, resp)
    print(f'  完成 {len(resB)},失败 {fails[0]}', flush=True)
    with open(os.path.join(A.out, 'traces.jsonl'), 'w', encoding='utf-8') as f:
        for q in sorted(set(resA) | set(resB)):
            s, resp = resA.get(q) or resB.get(q)
            f.write(json.dumps({'dialog_id': R[q]['dialog_id'], 'turn_id': R[q]['turn_id'],
                                'db_id': R[q]['db_id'], 'question': R[q]['question'],
                                'gold': R[q]['gold'], 'pred_sql': s, 'is_neg': ISNEG[q],
                                'pass': 'A' if q in resA else 'B',
                                'commit_before': COMMIT[q], 'response': resp},
                               ensure_ascii=False) + '\n')
    print(f'DONE  PassA {len(resA)} + PassB {len(resB)}  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
