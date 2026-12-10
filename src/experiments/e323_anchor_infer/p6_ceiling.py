#!/usr/bin/env python3
"""e323 合理性门:P6 单链上限 —— 假设 P6 在目标轮(gold 锚点 ≠ 上一轮)全部答对(加入正确簇;无正确簇则自成 1 票正确簇),
重算最大簇(平票按槽位),池级 QM / IM 最多涨多少。另给"P6 在所有追问轮全对"作更宽上限。"""
import json, os, sys
import numpy as np
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs', 'src/experiments/e323_anchor_infer']
import sel as S, p0_core as P
from anchor_labels import label
K = 5
for name in ('cache_dev_e313b', 'cache_dev_e316cfz'):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    base = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
    by = defaultdict(dict)
    for i, t in enumerate(T): by[t['did']][t['tid']] = i
    tgt = np.zeros(len(T), bool)
    for d, m in by.items():
        gs = [T[m[j]]['gold'] for j in sorted(m)]
        for j in sorted(m):
            if j > 0 and label(gs, j)[0] != '上一轮': tgt[m[j]] = True
    def flip(t, b):
        g = defaultdict(list); okc = None
        for c in t['cands']:
            if c['slot'] == K: continue
            e = S.exq(c['sql'], t['db'])
            if e: g[e['sig']].append(c['slot'])
            if e and c['ok']: okc = e['sig']
        key = okc if okc is not None else 'GOLD'; g[key].append(K)
        w = max(g, key=lambda s: (len(g[s]), -min(g[s])))
        return w == key if True else b
    for nm, mask in (('目标轮', tgt), ('全部追问', np.array([t['tid'] > 0 for t in T]))):
        q = base.copy()
        for i in np.where(mask)[0]: q[i] = flip(T[i], base[i])
        mb, mq = P.metr(T, base), P.metr(T, q); w = P.wl(T, base, q)
        print(f'{name} P6 {nm}({int(mask.sum())} 轮)全对上限:QM {mq["QM"]-mb["QM"]:+.2f} IM {mq["IM"]-mb["IM"]:+.2f}(轮 {w[0]}/{w[1]},段 {w[2]}/{w[3]})')
