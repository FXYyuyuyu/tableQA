#!/usr/bin/env python3
"""e168:收紧改判条件(事先可说清的三条),看改判精度能否超过盈亏线。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e168_pandas_ref']
import anatomy as A
from blocs import load
from transform_probe import run
import ref as RF

split = sys.argv[1] if len(sys.argv) > 1 else 'train'
keys, OK, SIG, FORM = load(split)
_, META, SQL, _ = A.load(split)
R = {(str(json.loads(l)['key'][0]), int(json.loads(l)['key'][1])): json.loads(l) for l in open(f'{RF.OUT}/refs_{split}.jsonl', encoding='utf-8')}
with ProcessPoolExecutor(max_workers=16) as ex: EX = dict(ex.map(RF.exec_ref, sorted({(v['code'], v['db']) for v in R.values()}), chunksize=4))
jobs = sorted({(SQL[(n, k)], META[k]['db']) for k in R for n in A.NM})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=16))
bm = RF.bloc_map()
C = defaultdict(Counter)
for k, v in R.items():
    st, ref = EX[(v['code'], v['db'])]
    if st != 'ok': continue
    g = defaultdict(list)
    for n in A.NM:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
    rep = lambda s: max(g[s], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
    lv = {s: RF.level(ref, RF.norm_rows(RAW[(SQL[(g[s][0], k)], v['db'])])) for s in g}
    L = max(lv.values())
    if L < 2 or lv[best] == L: continue
    tgt = max([s for s in g if lv[s] == L], key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
    good = OK[(rep(tgt), k)]; base = OK[(rep(best), k)]
    tags = ['全部改判', f'完全匹配' if L == 3 else '仅投影级', f'目标簇票≥2' if len(g[tgt]) >= 2 else '目标簇1票',
            '目标簇阵营≥2' if len({bm[n] for n in g[tgt]}) >= 2 else '目标簇单阵营', '首轮' if k[1] == 0 else '追问']
    if L == 3 and len(g[tgt]) >= 2: tags.append('完全匹配且票≥2')
    for t in tags:
        c = C[(v['gate'], t)]; c['n'] += 1; c['对'] += good; c['原对'] += base
for key, c in sorted(C.items()):
    print(f'  {key[0]:<8}{key[1]:<14} 改判 {c["n"]:>3}:改判后对 {c["对"]:>3}({100*c["对"]/c["n"]:3.0f}%)  原数票对 {c["原对"]:>3}  净 {c["对"]-c["原对"]:+d}')
