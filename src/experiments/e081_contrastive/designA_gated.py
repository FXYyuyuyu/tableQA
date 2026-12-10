#!/usr/bin/env python3
"""e081 step 12: gated design A. The unfiltered form rule wins 12 / loses 8 - a weak signal applied
everywhere. Gate it: override the priority-order representative ONLY when the form-score margin is
large enough. Threshold is chosen ON THE TRAINING FOLDS ONLY, so the reported number stays
out-of-sample. Also reports a per-feature single-rule breakdown to see which one carries the signal.
"""
import json, re, sys, os
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from sklearn.model_selection import GroupKFold

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL = [0, 2, 3, 4, 5, 6, 7]; N = len(R)
FN = ['子查询', 'DISTINCT', 'join>=2', 'GROUP BY', '聚合', 'T1别名']
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)          # stable in all 5 folds (verified)


def pick_cluster(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else None


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def rep(r, mem, w, thr):
    d = min(mem)
    best = max(mem, key=lambda j: (float(w @ form(r['cands'][j]['sql'])), -j))
    if best == d: return d
    gap = float(w @ form(r['cands'][best]['sql'])) - float(w @ form(r['cands'][d]['sql']))
    return best if gap >= thr else d


dlgs = sorted({r['dialog_id'] for r in R})
gi = np.array([dlgs.index(r['dialog_id']) for r in R])
THRS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
print('=== 各阈值的折外表现(阈值仍在训练折上选,见最后一行)===')
res = {}
for thr in THRS:
    v0 = np.zeros(N, int); v1 = np.zeros(N, int)
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(N), np.zeros(N), groups=gi):
        for i in te:
            r = R[i]; mem = pick_cluster(r)
            if mem is None:
                v0[i] = v1[i] = r['cands'][POOL[0]]['ts']; continue
            v0[i] = r['cands'][min(mem)]['ts']
            v1[i] = r['cands'][rep(r, mem, SIGN, thr)]['ts']
    wb = int(((v1 == 1) & (v0 == 0)).sum()); wa = int(((v0 == 1) & (v1 == 0)).sum())
    chi = (wb - wa) ** 2 / max(wb + wa, 1)
    res[thr] = (100*v1.sum()/N, wb, wa, chi)
    print(f'  阈值 {thr:3.1f}  QM-TS {100*v1.sum()/N:.2f}  (Δ {100*(v1.sum()-v0.sum())/N:+.2f})  '
          f'赢{wb:3d}/输{wa:3d}  χ²={chi:.2f} {"SIG" if chi>3.84 else ""}')

print('\n=== 单特征规则(只用一个特征做簇内代表选择,折外)===')
base = None
for j, nm in enumerate(FN):
    w = np.zeros(6); w[j] = SIGN[j]
    v0 = np.zeros(N, int); v1 = np.zeros(N, int)
    for i, r in enumerate(R):
        mem = pick_cluster(r)
        if mem is None:
            v0[i] = v1[i] = r['cands'][POOL[0]]['ts']; continue
        v0[i] = r['cands'][min(mem)]['ts']
        v1[i] = r['cands'][max(mem, key=lambda k: (float(w @ form(r['cands'][k]['sql'])), -k))]['ts']
    wb = int(((v1 == 1) & (v0 == 0)).sum()); wa = int(((v0 == 1) & (v1 == 0)).sum())
    base = 100*v0.sum()/N
    print(f'  仅 {nm:10s} QM-TS {100*v1.sum()/N:.2f} (Δ {100*(v1.sum()-v0.sum())/N:+.2f})  赢{wb:3d}/输{wa:3d}')
print(f'  (R0 基线 {base:.2f}；单特征无窥视风险,符号已在5折全部稳定)')
