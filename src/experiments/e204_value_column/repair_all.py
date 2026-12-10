#!/usr/bin/env python3
"""e204 (d):投票前对所有候选做"值落错列"修复(修复后须执行成功),再简化数票;train 官方口径(删 DISTINCT)标签。"""
import json, os, random, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e204_value_column', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
import j5 as J
from transform_probe import canon
import nodistinct as N
import importlib.util as iu
sp = iu.spec_from_file_location('vc', 'src/experiments/e204_value_column/j5.py'); VC = iu.module_from_spec(sp); sp.loader.exec_module(VC)

d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
NEW = {}
for n in P:
    for k in keys:
        r = VC.repair(d['SQ'][(n, k)], META[k]['db'])
        if r: NEW[(n, k)] = r
jobs = sorted({(s, META[k]['db']) for (n, k), s in NEW.items()} | {(META[k]['gold'], META[k]['db']) for (n, k) in NEW})
with ProcessPoolExecutor(max_workers=16) as ex: RAWN = dict(ex.map(N.job, jobs, chunksize=8))
from transform_probe import run
with ProcessPoolExecutor(max_workers=16) as ex: RAWS = dict(ex.map(run, sorted({(s, META[k]['db']) for (n, k), s in NEW.items()}), chunksize=8))
SIG2 = dict(d['SIG']); LAB2 = {}
used = 0
for (n, k), s in NEW.items():
    r = RAWS[(s, META[k]['db'])]
    if r is None: continue
    used += 1; SIG2[(n, k)] = canon(r)
    a, g = RAWN[(s, META[k]['db'])], RAWN[(META[k]['gold'], META[k]['db'])]
    LAB2[(n, k)] = a is not None and g is not None and canon(a) == canon(g)
lab2 = lambda n, k: LAB2[(n, k)] if (n, k) in LAB2 else d['lab'](n, k)
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
def vote(S, L, k):
    g = defaultdict(list)
    for n in P:
        if S[(n, k)] is not None: g[S[(n, k)]].append(n)
    if not g: return L(P[0], k)
    b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
    return L(max(g[b], key=lambda x: (d['FORM'][(x, k)], -P.index(x))), k)
b0 = {k: vote(d['SIG'], d['lab'], k) for k in keys}; b1 = {k: vote(SIG2, lab2, k) for k in keys}
w = sum(b1[k] and not b0[k] for k in keys); l = sum(b0[k] and not b1[k] for k in keys)
dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
fn = [0] * 5
for k in keys: fn[fold[META[k]['db']]] += (b1[k] and not b0[k]) - (b0[k] and not b1[k])
print(f'修复候选 {len(NEW)} 条(执行成功 {used});候选级 错→对 {sum(LAB2[x] and not d["lab"](*x) for x in LAB2)} / 对→错 {sum(d["lab"](*x) and not LAB2[x] for x in LAB2)}')
print(f'池:QM {100*np.mean(list(b0.values())):.2f} → {100*np.mean(list(b1.values())):.2f};IM {100*np.mean([all(b0[k] for k in ks) for ks in D.values()]):.2f} → {100*np.mean([all(b1[k] for k in ks) for ks in D.values()]):.2f};赢 {w} / 输 {l};折 {fn}')
