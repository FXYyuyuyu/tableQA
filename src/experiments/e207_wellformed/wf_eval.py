#!/usr/bin/env python3
"""e207 评估(零参数):各规则在 gold 上的成立率(验证规则,非调参)、池内候选违反数;硬过滤(投票前剔除违反者,若仍有不违反者)对 T1 的 赢 / 输。"""
import os, random, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e207_wellformed']
import j5 as J
import rules as RU

split = sys.argv[1] if len(sys.argv) > 1 else 'train'
d = J.build(split); keys = d['keys']; P = d['P']; META = d['META']
V = {}
gc = Counter(); pc = Counter(); pcw = Counter()
for k in keys:
    db = META[k]['db']
    gv = RU.violations(META[k]['gold'], db) or []
    for r in gv: gc[r] += 1
    for n in P:
        v = RU.violations(d['SQ'][(n, k)], db); V[(n, k)] = v or []
        for r in V[(n, k)]: pc[r] += 1; pcw[r] += not d['lab'](n, k)
print(f'## {split}:{len(keys)} 轮')
for r in ('F1', 'F4', 'F5', 'F7'):
    print(f'   {r}:gold 违反 {gc[r]}(成立率 {100*(1-gc[r]/len(keys)):.2f}%);池内候选违反 {pc[r]} 条·轮,其中答错 {pcw[r]}({100*pcw[r]/max(pc[r],1):.0f}%)')
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
def vote(k, rules):
    keep = [n for n in P if not (set(V[(n, k)]) & rules)] if rules else P
    keep = keep or P
    g = defaultdict(list)
    for n in keep:
        if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append(n)
    if not g: return d['lab'](P[0], k)
    b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
    return d['lab'](max(g[b], key=lambda x: (d['FORM'][(x, k)], -P.index(x))), k)
base = {k: vote(k, set()) for k in keys}
for rules in ({'F1'}, {'F4'}, {'F5'}, {'F7'}, {'F1', 'F4', 'F5', 'F7'}):
    v = {k: vote(k, rules) for k in keys}
    w = sum(v[k] and not base[k] for k in keys); l = sum(base[k] and not v[k] for k in keys); fn = [0] * 5
    for k in keys: fn[fold[META[k]['db']]] += (v[k] and not base[k]) - (base[k] and not v[k])
    print(f'   硬过滤 {"+".join(sorted(rules)):<12}:QM {100*np.mean(list(v.values())):.2f}(基 {100*np.mean(list(base.values())):.2f})'
          f' IM {100*np.mean([all(v[k] for k in ks) for ks in D.values()]):.2f}(基 {100*np.mean([all(base[k] for k in ks) for ks in D.values()]):.2f})'
          f';赢 {w} / 输 {l};折 {fn}')
