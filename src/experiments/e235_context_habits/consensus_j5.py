#!/usr/bin/env python3
"""e236 J5:追问轮 t,本链(e055fp,e215d)上一轮答案 vs 部署池(e224sboth)上一轮选中答案:执行结果是否不同;不同时谁对;本轮本链对错。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints', 'src/experiments/e163_first_error', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from h1_rule import rewrite as h1b
from first_error import ts
import nodistinct as N
from transform_probe import canon
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
def load(p):
    lines = [l.rstrip('\n') for l in open(p, encoding='utf-8')]; it = iter(lines); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]
pool = load('src/experiments/e224_follow_context/out/pred_e224sboth_X.sql')
T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
own = [T[(str(r['dialog_id']), r['turn_id'])]['pred_sql'] for r in R]
with ProcessPoolExecutor(16) as ex:
    pts = list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(pool, R)], chunksize=8))
    ots = list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(own, R)], chunksize=8))
    pres = dict(ex.map(N.job, sorted({(s, r['db_id']) for s, r in zip(pool + own, R + R)}), chunksize=16))
same = lambda a, b, db: pres.get((a, db)) is not None and pres.get((b, db)) is not None and canon(pres[(a, db)]) == canon(pres[(b, db)])
idx = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
C = Counter()
for t, r in enumerate(R):
    if r['turn_id'] == 0: continue
    p = idx[(str(r['dialog_id']), r['turn_id'] - 1)]
    if same(own[p], pool[p], r['db_id']): C['上一轮一致'] += 1; continue
    k = ('本链对' if ots[p] else '本链错') + '·' + ('池对' if pts[p] else '池错')
    C[k] += 1; C[k + '|本轮本链对' if ots[t] else k + '|本轮本链错'] += 1
n = sum(v for k, v in C.items() if '|' not in k)
print(f'dev 追问 {n} 轮:上一轮 本链与池执行结果一致 {C["上一轮一致"]}({100*C["上一轮一致"]/n:.1f}%),不一致 {n - C["上一轮一致"]}')
for k in ('本链错·池对', '本链对·池错', '本链错·池错', '本链对·池对'):
    print(f'   {k:<10} {C[k]:>4} 轮;本轮本链 对 {C[k + "|本轮本链对"]} / 错 {C[k + "|本轮本链错"]}')
