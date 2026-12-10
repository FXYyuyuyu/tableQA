#!/usr/bin/env python3
"""e274:执行正确但 EM 只在 SELECT 不匹配的轮 —— 列出并按写法差异归类(COUNT(*) vs COUNT(列)、* vs 列名、多 / 少列、聚合列不同、列限定)。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import anatomy as A
from eval.evaluation import Evaluator
import sqlglot
from sqlglot import exp
OUT = 'src/experiments/e160_shape_values/out'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open(f'{OUT}/pred_e268_B.sql', encoding='utf-8')]; it = iter(lines); PRED = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): PRED.append(next(it))
TSF = {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(f'{OUT}/dev_ts_e268_B.txt').read())}
EV = Evaluator()


def sel_items(sql):
    try: a = sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception: return None
    s = a if isinstance(a, exp.Select) else a.find(exp.Select)
    return [e.sql(dialect='sqlite').lower() for e in s.expressions] if s else None


c = Counter(); ex = defaultdict(list)
for q, (s, r) in enumerate(zip(PRED, R)):
    if (int(r['dialog_id']), r['turn_id']) in TSF: continue
    try:
        p, g = A.parsed(s, r['db_id']), A.parsed(r['gold'], r['db_id'])
        if EV.eval_exact_match(p, g): continue
        pm = EV.eval_partial_match(p, g)
    except Exception: continue
    bad = [k for k in ('select', 'where', 'group', 'order', 'and/or', 'IUEN', 'keywords') if pm.get(k, {}).get('f1', 1) < 1]
    if bad != ['select']: continue
    ps, gs = sel_items(s), sel_items(r['gold'])
    if ps is None or gs is None: k = '解析失败'
    else:
        pc = ' '.join(ps); gc = ' '.join(gs)
        if re.search(r'count\(\*\)', gc) and re.search(r'count\((?!\*)', pc): k = 'gold COUNT(*) / 我们 COUNT(列)'
        elif re.search(r'count\(\*\)', pc) and re.search(r'count\((?!\*)', gc): k = 'gold COUNT(列) / 我们 COUNT(*)'
        elif 'distinct' in gc and 'distinct' not in pc: k = 'gold 聚合里 DISTINCT / 我们没有'
        elif 'distinct' in pc and 'distinct' not in gc: k = '我们聚合里 DISTINCT / gold 没有'
        elif len(ps) != len(gs): k = f'列数不同(我们 {len(ps)} / gold {len(gs)})'
        else: k = '同列数、列或表不同'
    c[k] += 1; ex[k].append(f'   我们: {s}\n   gold: {r["gold"]}')
for k, v in c.most_common(): print(f'{k}: {v}')
for k in list(c)[:4]:
    print(f'### {k}'); print('\n'.join(ex[k][:3]))
