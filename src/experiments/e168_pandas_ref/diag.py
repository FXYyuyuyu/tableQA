#!/usr/bin/env python3
"""e168 诊断:参照解为什么在带内只对 27%——与 gold 的差异层级(完全 / 投影级 / 行级)× 首轮/追问;
以及按"胜出簇 vs 次大簇 差异层级"分,裁决改判的对错。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e168_pandas_ref']
import anatomy as A
from blocs import load
from transform_probe import run, canon
import ref as RF

split = sys.argv[1] if len(sys.argv) > 1 else 'train'
keys, OK, SIG, FORM = load(split)
_, META, SQL, _ = A.load(split)
R = {(str(json.loads(l)['key'][0]), int(json.loads(l)['key'][1])): json.loads(l) for l in open(f'{RF.OUT}/refs_{split}.jsonl', encoding='utf-8')}
with ProcessPoolExecutor(max_workers=16) as ex: EX = dict(ex.map(RF.exec_ref, sorted({(v['code'], v['db']) for v in R.values()}), chunksize=4))
jobs = sorted({(SQL[(n, k)], META[k]['db']) for k in R for n in A.NM} | {(META[k]['gold'], META[k]['db']) for k in R})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=16))
E = {tuple(x['key']): x for x in json.load(open(f'{RF.OUT}/eval_{split}.json'))}
T = defaultdict(Counter); D = defaultdict(Counter)
for k, v in R.items():
    st, ref = EX[(v['code'], v['db'])]
    gold = RF.norm_rows(RAW[(META[k]['gold'], v['db'])])
    lv = 'error' if st != 'ok' else {3: '完全', 2: '投影级', 0: '行级不同'}[RF.level(ref, gold)]
    T[(v['gate'], '首轮' if k[1] == 0 else '追问')][lv] += 1
    g = defaultdict(list)
    for n in A.NM:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    o = sorted(g, key=lambda s: -len(g[s]))
    r1, r2 = RF.norm_rows(RAW[(SQL[(g[o[0]][0], k)], v['db'])]), RF.norm_rows(RAW[(SQL[(g[o[1]][0], k)], v['db'])])
    top = '前两簇只差投影' if RF.level(r1, r2) >= 2 else '前两簇行级不同'
    e = E[(k[0], k[1])]
    if e['change']: D[(v['gate'], top)]['改判对' if e['new_ok'] else '改判错'] += 1
    D[(v['gate'], top)]['轮'] += 1
print(f'## {split} 参照解与 gold 的差异层级')
for key, c in sorted(T.items()): print(f'  {key}: ' + ' / '.join(f'{a} {b}' for a, b in c.most_common()))
print('## 按前两簇差异层级:改判对/错')
for key, c in sorted(D.items()): print(f'  {key}: 轮 {c["轮"]},改判对 {c["改判对"]} / 错 {c["改判错"]}')
