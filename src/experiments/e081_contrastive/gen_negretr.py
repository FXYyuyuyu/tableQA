#!/usr/bin/env python3
"""生成端干预:否定/排除类问句的定向检索(e096)。

诊断依据(第 40 节):
  * 否定类问句 46 轮(3.8%),**所有通道都崩**:检索四人组 67.24→39.67(−27.57)、
    no-think −33.49、NL-only −44.38;池 oracle 也掉 12.46pp
  * 挖出的高精度证伪规则里,否定相关的三条簇级精度 88.9–100%:
    `q_not + 有 JOIN`(100%)、`q_not + 无否定运算符`(91.7%)、`q_not + 返回空`(88.9%)
    ⇒ **模型把"没有 X 的 Y"写成了 JOIN,而不是 EXCEPT / NOT IN**
  * 训练集转移索引 5995 条中否定类 **228 条(3.8%)**,其 gold 结构分布
    **NOT IN 97 / EXCEPT 81 / NOT-!= 35 / 无否定结构 15** ⇒ 素材充分

干预(单变量,仅在否定类问句上生效,其余轮次与 e055 完全一致):
  1. 强制召回训练集中**同 op 的否定类转移示例**(而不是按相似度召回,后者召不到否定题)
  2. 附一条结构提醒:"没有/从不/除了"类问句在本数据集上的 gold 主要是 EXCEPT 或 NOT IN,
     用 JOIN 表达"存在"关系时无法表达"不存在"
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
from mtsql.planning.transition import classify_op

NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
HINT = """This follow-up question contains a NEGATION or EXCLUSION ("not / never / without / except /
other than / no ..."). Note how the gold examples above express it: in this database family,
"the X that have no Y" is written with EXCEPT or NOT IN over two SELECTs — NOT with a JOIN.
A JOIN can only express "there exists a related row"; it cannot express "there is no related row".
Before writing the SQL, decide explicitly: is this asking for set difference (EXCEPT / NOT IN),
or a simple inequality on a column (!= / <>)? Then write the SQL."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--out', default='src/runs/e096_negretr')
    ap.add_argument('--k', type=int, default=4, help='注入的否定类示例条数')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--limit_dialogs', type=int, default=0)
    a = ap.parse_args()
    ti = json.load(open('src/runs/_transition_index_sparc.json'))
    NEGEX = defaultdict(list)
    for op, items in ti.items():
        for it in items:
            if re.search(NEG, ' ' + re.sub(r'\s+', ' ', (it.get('cur_q') or '').lower()) + ' '):
                NEGEX[op].append(it)
    print('  否定类示例池:' + ', '.join(f'{k} {len(v)}' for k, v in NEGEX.items()), flush=True)
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti_), t in ref.items(): by[d][ti_] = t
    os.makedirs(a.out, exist_ok=True)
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

    def negblock(q):
        op = classify_op(q)
        pool = NEGEX.get(op) or [x for v in NEGEX.values() for x in v]
        ex = pool[:a.k]
        if not ex: return ''
        lines = ['Gold examples of NEGATION / EXCLUSION follow-ups (how the SQL expresses "not"):']
        for i, e in enumerate(ex, 1):
            lines.append(f'Example {i}:\n  Previous SQL: {e["prev_sql"]}\n'
                         f'  Follow-up question: {e["cur_q"]}\n  Correct SQL: {e["cur_sql"]}')
        return '\n'.join(lines) + '\n\n' + HINT + '\n\n'

    def run_dialog(d):
        recs = []; hist = []
        for ti_ in sorted(by[d]):
            t = by[d][ti_]; db = t['db_id']
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            is_neg = bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', t['question'].lower()) + ' '))
            if is_neg:
                msgs[-1]['content'] = negblock(t['question']) + msgs[-1]['content']
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception as e:
                fails[0] += 1; resp = ''
                if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:140]}', flush=True)
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            hist.append({'q': t['question'], 'resp': resp})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti_, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'is_neg': is_neg, 'response': resp})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    if a.limit_dialogs: dl = dl[:a.limit_dialogs]
    tp = os.path.join(a.out, 'traces.jsonl')
    keep = []
    if a.resume and os.path.exists(tp):
        done = defaultdict(list)
        for l in open(tp, encoding='utf-8'):
            if l.strip():
                r = json.loads(l); done[str(r['dialog_id'])].append(r)
        ok = {d for d, rs in done.items() if len(rs) == len(by[d]) and all(r['pred_sql'] for r in rs)}
        keep = [r for d in sorted(ok, key=int) for r in sorted(done[d], key=lambda x: x['turn_id'])]
        dl = [d for d in dl if d not in ok]
        print(f'  续跑:复用 {len(ok)} 段 / {len(keep)} 轮,待生成 {len(dl)} 段', flush=True)
    n = len(keep); nn = sum(1 for r in keep if r.get('is_neg'))
    with open(tp, 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1; nn += r['is_neg']
            f.flush()
            if n % 200 < len(recs):
                print(f'  {n}/1203  否定轮 {nn}  失败 {fails[0]}', flush=True)
                if fails[0] > 0.02 * max(n - len(keep), 1) and n - len(keep) > 100:
                    print('  !! 失败率 >2%,中止'); break
    print(f'DONE n={n}  否定轮 {nn}  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
