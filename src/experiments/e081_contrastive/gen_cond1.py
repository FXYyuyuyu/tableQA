#!/usr/bin/env python3
"""e101:单槽 + 一致历史链 + 两条规则的条件式结构引导。

e100 诊断给出的三条修正:
  (1) **单槽**:e100 改 3 个槽 → 三条历史链同时被扰动;932 个"完全无关"轮里 26-29% 的 SQL 变了。
      e097 只改 1 个槽,污染限制在一条链内,其余 7 槽历史不变。
      (注:槽间错误一致率 66.0%→65.3% 几乎未变,所以"稀释解相关性"不是原因,**历史污染才是**。)
  (2) **一致历史链**:触发轮用**部署已提交的 SQL**(pred_F.sql)作历史;
      其后下游轮用更新后的历史重跑。与 e097 同一套两遍流程。
  (3) **只留 EXCEPT/NOT IN 与 INTERSECT**:e100 上它们是 +20.8 / +17.4;
      ORDER BY+LIMIT 只有 +2.4、DISTINCT −13.1(且掉在完全无关轮 = 污染),均剔除。
触发面 57 轮(4.7%),加下游 28 轮,共 85 轮需生成。
"""
import argparse, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals

NEG = (r'\b(not|never|without|except|excluding|other than|no |don\'t|doesn\'t|didn\'t|'
       r'the latter|the former|yet)\b')
INT = r'\bboth\b|\bas well as\b|\band also\b'
T_NEG = """This question asks about ABSENCE ("the X that have no Y", "X but not Y", "never ...").
A JOIN expresses "there EXISTS a related row" — it cannot express "there is NO related row".
Use **EXCEPT** between two SELECTs, or **NOT IN** over a subquery.
(If the question instead compares a single column to a value — "not from Australia" — then a plain
`!=` is right and no set operator is needed.)
When you do use EXCEPT or INTERSECT, both sides must SELECT the same number of columns."""
T_INT = """This question asks for rows that satisfy TWO memberships at once ("both A and B").
A JOIN, or two ANDed conditions on the same row, cannot express membership in two different result
sets. Use **INTERSECT** between the two SELECTs.
Both sides of INTERSECT must SELECT the same number of columns."""


def rules_for(q):
    ql = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    out = []
    if re.search(NEG, ql): out.append(('neg', T_NEG))
    if re.search(INT, ql): out.append(('inter', T_INT))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='src/runs/e101_cond1')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl',
                                     encoding='utf-8')]
    N = len(R)
    COMMIT = [l.strip() for l in open('src/experiments/e081_contrastive/pred_F.sql',
                                      encoding='utf-8') if l.strip()]
    assert len(COMMIT) == N, (len(COMMIT), N)
    byd = defaultdict(list)
    for q, r in enumerate(R): byd[str(r['dialog_id'])].append(q)
    for d in byd: byd[d].sort(key=lambda q: R[q]['turn_id'])
    TRIG = [rules_for(R[q]['question']) for q in range(N)]
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=a.out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=True, retries=8, backoff=8)
    _vm = {}
    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    fails = [0]

    def gen(q, hist_sqls):
        r = R[q]; db = r['db_id']
        prev = sorted(qq for qq in byd[str(r['dialog_id'])] if R[qq]['turn_id'] < r['turn_id'])
        inter = [{'utterance': R[qq]['question'], 'query': f'SQL: {s}'}
                 for qq, s in zip(prev, hist_sqls)] + [{'utterance': r['question']}]
        msgs = [dict(m) for m in pm.build(db, inter)]
        rs = TRIG[q]
        if rs:
            blk = ('Before writing the SQL, note the following about the CURRENT question:\n\n'
                   + '\n\n'.join(t for _, t in rs)
                   + '\n\nThen output the SQL on one line starting with "SQL: ".\n\n')
            msgs[-1]['content'] = blk + msgs[-1]['content']
        try:
            resp = llm.chat(msgs, max_tokens=4000, think=True)
        except Exception as e:
            fails[0] += 1; resp = ''
            if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:130]}', flush=True)
        return (snap(structured_postprocess(resp, VDB(db)), db) if resp else ''), resp

    negq = [q for q in range(N) if TRIG[q]]
    print(f'Pass A:{len(negq)} 触发轮(neg {sum(1 for q in negq if any(n=="neg" for n,_ in TRIG[q]))}'
          f' / inter {sum(1 for q in negq if any(n=="inter" for n,_ in TRIG[q]))}),'
          f'历史 = 配置 F 已提交的 SQL', flush=True)
    def pA(q):
        prev = sorted(qq for qq in byd[str(R[q]['dialog_id'])] if R[qq]['turn_id'] < R[q]['turn_id'])
        return q, gen(q, [COMMIT[qq] for qq in prev])
    resA = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for q, v in ex.map(pA, negq): resA[q] = v
    print(f'  完成 {len(resA)},失败 {fails[0]}', flush=True)
    C2 = list(COMMIT)
    for q, (s, _) in resA.items():
        if s: C2[q] = s
    downq = []
    for v in byd.values():
        hit = False
        for q in v:
            if hit: downq.append(q)
            if TRIG[q]: hit = True
    print(f'Pass B:{len(downq)} 下游轮,历史 = 已替换触发轮后的提交链', flush=True)
    def pB(q):
        prev = sorted(qq for qq in byd[str(R[q]['dialog_id'])] if R[qq]['turn_id'] < R[q]['turn_id'])
        return q, gen(q, [C2[qq] for qq in prev])
    resB = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for q, v in ex.map(pB, downq): resB[q] = v
    print(f'  完成 {len(resB)},失败 {fails[0]}', flush=True)
    with open(os.path.join(a.out, 'traces.jsonl'), 'w', encoding='utf-8') as f:
        for q in sorted(set(resA) | set(resB)):
            s, resp = resA.get(q) or resB.get(q)
            f.write(json.dumps({'dialog_id': R[q]['dialog_id'], 'turn_id': R[q]['turn_id'],
                                'db_id': R[q]['db_id'], 'question': R[q]['question'],
                                'gold': R[q]['gold'], 'pred_sql': s,
                                'rules': [n for n, _ in TRIG[q]],
                                'pass': 'A' if q in resA else 'B',
                                'commit_before': COMMIT[q], 'response': resp},
                               ensure_ascii=False) + '\n')
    print(f'DONE  PassA {len(resA)} + PassB {len(resB)}  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
