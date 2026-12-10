#!/usr/bin/env python3
"""e100:**条件式**结构引导 —— 只在问句含对应线索时注入那一条规则。

e099(常驻 10 类映射)的分离结果:
  目标结构全中 —— EXCEPT/NOT IN 命中率 66.0→88.7(+22.6)、INTERSECT 52.2→73.9(+21.7)、
  ORDER BY+LIMIT 78.0→87.2(+9.1)、嵌套 68.1→77.3(+9.2);**误用率几乎不变**(+0.00~+0.08)
  但候选级 TS **−3.49 / −2.91 / −3.82**(三配置),64 胜 106 负。
  算账:被瞄准的四类共 359 轮,命中提升的收益上限约 +40 轮;实际净 −42 轮
  ⇒ 在那 359 轮上赚的,被其余 844 轮上亏的吃掉还倒欠。**20 行引导常驻在每一轮的提示词里。**

e100 改为条件注入(与 e097 的否定路由同形,但推广到三类线索):
  * 只注入**匹配到的那一条**规则,不匹配则提示词与原版**逐字相同**
  * 只保留 e099 里**确实改善**的三类:EXCEPT/NOT IN、INTERSECT、ORDER BY+LIMIT/极值
    (DISTINCT 在 e099 里 −6.6、GROUP BY 已 94.3% 饱和 −1.6,均剔除)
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

RULES = [
    ('neg', r'\b(not|never|without|except|excluding|other than|no |don\'t|doesn\'t|didn\'t|'
            r'the latter|the former|yet)\b',
     """This question asks about ABSENCE ("the X that have no Y", "X but not Y", "never ...").
A JOIN expresses "there EXISTS a related row" — it cannot express "there is NO related row".
Use **EXCEPT** between two SELECTs, or **NOT IN** over a subquery.
(If the question instead compares a single column to a value — "not from Australia" — then a plain
`!=` is right and no set operator is needed.)"""),
    ('inter', r'\bboth\b|\bas well as\b|\band also\b',
     """This question asks for rows that satisfy TWO memberships at once ("both A and B").
A JOIN or two ANDed conditions on the same row cannot express membership in two different result
sets. Use **INTERSECT** between the two SELECTs."""),
    ('super', r'\b(the most|the least|the largest|the smallest|the highest|the lowest|maximum|'
              r'minimum|oldest|youngest|longest|shortest|top |most recently|earliest|'
              r'most frequently|most common|fewest)\b',
     """This question asks for an EXTREME ("the most / the largest / the highest / top ...").
Two correct forms: **ORDER BY <the measure> DESC|ASC LIMIT 1**, or a subquery with
**MAX()/MIN()** when the extreme is being compared against. Returning all rows unordered,
or filtering by a guessed value, is wrong."""),
]


def block(q):
    ql = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    hits = [(n, t) for n, pat, t in RULES if re.search(pat, ql)]
    if not hits: return '', []
    body = '\n\n'.join(t for _, t in hits)
    return ('Before writing the SQL, note the following about the CURRENT question:\n\n'
            + body + '\n\nThen output the SQL on one line starting with "SQL: ".\n\n'), \
           [n for n, _ in hits]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--variant', default='e055', choices=('e055', 'e054', 'e057'))
    ap.add_argument('--out', default='')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--limit_dialogs', type=int, default=0)
    a = ap.parse_args()
    VAR = {'e055': dict(transition_k=6), 'e054': dict(transition_k=4),
           'e057': dict(transition_k=6, transition_embed=True)}[a.variant]
    out = a.out or (f'src/runs/e100_cond' if a.variant == 'e055'
                    else f'src/runs/e100_cond_{a.variant}')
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
    llm = DashScopeClient(model='qwen3-8b', think=True, retries=8, backoff=8)
    _vm = {}
    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    fails = [0]; nfire = [0]

    def run_dialog(d):
        recs = []; hist = []
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            blk, tags = block(t['question'])
            if blk:
                msgs[-1]['content'] = blk + msgs[-1]['content']; nfire[0] += 1
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception as e:
                fails[0] += 1; resp = ''
                if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:130]}', flush=True)
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            hist.append({'q': t['question'], 'resp': resp})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'rules': tags, 'response': resp})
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
    n = len(keep)
    with open(tp, 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            f.flush()
            if n % 200 < len(recs):
                print(f'  {n}/1203  触发 {nfire[0]}  失败 {fails[0]}', flush=True)
                if fails[0] > 0.02 * max(n - len(keep), 1) and n - len(keep) > 100:
                    print('  !! 失败率 >2%,中止'); break
    print(f'DONE n={n}  触发 {nfire[0]}({100*nfire[0]/max(n,1):.1f}%)  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
