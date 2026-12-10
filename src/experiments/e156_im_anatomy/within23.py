#!/usr/bin/env python3
"""e156-C:一轮定生死且"正确写法就在胜出簇内"的轮:逐条导出部署提交写法 vs 簇内各写法(TS 对错)。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues

keys, META, SQL, TSL = A.load('dev')
OK = {(k.split('|')[0], int(k.split('|')[1])): v for k, v in json.load(open('src/experiments/e156_im_anatomy/deploy_ts.json')).items()}
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
lines = [l.rstrip('\n') for l in open('src/experiments/e154_ts_hedge/out/pred_e154_X.sql', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
it = iter(lines); pred = {}
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): pred[(str(i), j)] = next(it)
Dv = load_dialogues('sparc', 'dev')
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
S = [next(k for k in ks if not OK[k]) for ks in D.values() if sum(not OK[k] for k in ks) == 1]
jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in S} | {(pred[k], META[k]['db']) for k in S} | {(META[k]['gold'], META[k]['db']) for k in S})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
CAN = {a: canon(r) for a, r in RAW.items()}
out = []
for k in S:
    db = META[k]['db']; pc = CAN.get((pred[k], db))
    mem = [n for n in A.NM if CAN.get((SQL[(n, k)], db)) == pc and pc is not None]
    good = [n for n in mem if TSL[(n, k)]]
    if not good: continue
    out.append(k)
    turns = Dv[int(k[0])]['interaction']
    print(f'\n##### {k} db={db}  簇 {len(mem)} 票,其中 TS 对 {len(good)}')
    for j in range(k[1]): print(f'  Q{j}: {turns[j]["utterance"]}')
    print(f'  Q*: {turns[k[1]]["utterance"]}\n  GOLD : {META[k]["gold"]}\n  部署 : {pred[k]}')
    seen = set()
    for n in mem:
        s = SQL[(n, k)]
        if s in seen: continue
        seen.add(s); c = sum(1 for m in mem if SQL[(m, k)] == s)
        print(f'   {"✓" if TSL[(n, k)] else "✗"} ×{c} {s}')
print(f'\n合计 {len(out)} 轮')
