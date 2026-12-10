#!/usr/bin/env python3
"""e099:结构显式引导 —— 先判定**结构算子**,再生成 SQL。

依据(`struct_mining.py`,全部在 train 140 个库上挖):
  统一偏差:**三种集合运算全部退化成 JOIN** —— EXCEPT/NOT IN 漏检时 77% 改用 JOIN,
  INTERSECT 漏检 74% 改用 JOIN,DISTINCT 漏检 57% 改用 JOIN。
  命中率:UNION 35.0% / INTERSECT 60.9% / DISTINCT 74.9% / EXCEPT 75.5% /
          嵌套 80.6% / GROUP BY 89.7% / ORDER+LIMIT 90.2% / COUNT 97.8% / LIKE 100.0%
  线索词 lift:either 148x→UNION;both 50.7x→INTERSECT;without/never/yet/latter/former 24.7x→EXCEPT;
              contains/starts/letter 45.4x→LIKE;sum/total/quantity 45.4/34.9/31.2x→SUM;
              average 19.3x→AVG;best/minimum/maximum 26.9/24.7/21.7x→MAX/MIN;
              two/least/more/than 24.4/14.3/14.2/8.1x→HAVING;distinct/unique/different 14.6/11.2/8.6x→DISTINCT

**设计约束(来自此前失败)**:e084 让模型先声明答案形态(投影/表)→ 投影一致率 51.1%→37.2%;
e085–e090 让模型携带 OUTPUT 槽 → 同源对照净效应 −0.37。
⇒ **只约束结构算子,绝不约束投影/表集合/输出列** —— 那些必须留给端到端隐式决定。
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

GUIDE = """Before the SQL, write one line "SET_OP: ..." naming the SQL operator the CURRENT question
requires. **Most questions require none — then write "SET_OP: none".** Only name an operator when
the question's wording clearly matches one of these:

  "not / never / without / don't / other than / no ... / the latter / the former / yet"
      -> SET DIFFERENCE: EXCEPT, or NOT IN over a subquery
  "both ... and / among ... and / as well as" (one row must satisfy TWO memberships)
      -> SET INTERSECTION: INTERSECT
  "either ... or" (rows from two different conditions, combined)
      -> UNION
  "distinct / unique / different / the various"
      -> DISTINCT
  "at least N / more than N / fewer than N" counted PER GROUP
      -> GROUP BY ... HAVING count(*) <comparison> N
  "the most / the least / the largest / the smallest / highest / lowest / top / earliest /
   most recently / most frequently / most common"
      -> ORDER BY ... DESC|ASC LIMIT 1   (or MAX()/MIN() in a subquery when comparing to an extreme)
  "average / mean"  -> AVG      "total / sum of / amount / quantity"  -> SUM
  "how many / number of / count of"  -> COUNT
  "contains / starts with / ends with / has the letter / has the word"  -> LIKE
  "for each / per / by each / for every"  -> GROUP BY

ONE RULE MATTERS MOST — a JOIN expresses "there EXISTS a related row". It CANNOT express:
  * "there is NO related row"       -> you need EXCEPT or NOT IN
  * "must be in BOTH sets"          -> you need INTERSECT
If the question is about absence or about double membership and you find yourself writing a JOIN,
stop and use the set operator instead.

Two guards, both matter:
  * Do NOT reach for an operator that the question's wording does not call for. A question that
    simply asks for a column, or narrows a previous answer, needs "SET_OP: none". Adding UNION,
    INTERSECT, EXCEPT or DISTINCT that the question did not ask for makes the answer wrong.
  * Decide ONLY the operator here. Do NOT decide the output columns, the tables, or the filters in
    this line — those you work out while writing the SQL.
Then output the SQL on one line starting with "SQL: "."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--variant', default='e055', choices=('e055', 'e054', 'e057', 'nothink'))
    ap.add_argument('--out', default='')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--limit_dialogs', type=int, default=0)
    a = ap.parse_args()
    VAR = {'e055': dict(transition_k=6), 'e054': dict(transition_k=4),
           'e057': dict(transition_k=6, transition_embed=True),
           'nothink': dict(transition_k=0)}[a.variant]
    THINK = a.variant != 'nothink'
    out = a.out or (f'src/runs/e099_struct' if a.variant == 'e055'
                    else f'src/runs/e099_struct_{a.variant}')
    os.makedirs(out, exist_ok=True)
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti), t in ref.items(): by[d][ti] = t
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    base.update(VAR)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=THINK, retries=8, backoff=8)
    _vm = {}
    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    fails = [0]

    def run_dialog(d):
        recs = []; hist = []
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            msgs[-1]['content'] = GUIDE + '\n\n' + msgs[-1]['content']
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=THINK)
            except Exception as e:
                fails[0] += 1; resp = ''
                if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:130]}', flush=True)
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            body = re.sub(r'(?s)<think>.*?</think>', '', resp or '')
            m = re.search(r'^\s*SET_OP\s*:\s*(.+)$', body, re.M | re.I)
            hist.append({'q': t['question'], 'resp': resp})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'structure': (m.group(1).strip()[:120] if m else ''), 'response': resp})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    if a.limit_dialogs: dl = dl[:a.limit_dialogs]
    tp = os.path.join(out, 'traces.jsonl')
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
    n = len(keep); ns = sum(1 for r in keep if r.get('structure'))
    with open(tp, 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1; ns += bool(r['structure'])
            f.flush()
            if n % 200 < len(recs):
                print(f'  {n}/1203  有 SET_OP 行 {100*ns/max(n,1):.0f}%  失败 {fails[0]}', flush=True)
                if fails[0] > 0.02 * max(n - len(keep), 1) and n - len(keep) > 100:
                    print('  !! 失败率 >2%,中止'); break
    print(f'DONE n={n}  有 SET_OP 行 {ns} ({100*ns/max(n,1):.1f}%)  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
