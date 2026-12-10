#!/usr/bin/env python3
"""e081 step 10: design A proper — intra-cluster representative choice on the 7-candidate pool.

The surface mine showed the discriminating axis inside a cluster is NOT projection (all members
return identical rows/cols on the dev DB so projections coincide) but DERIVATION FORM:
subquery vs join, DISTINCT, GROUP BY. Those change behaviour on the other test-suite DBs, which is
exactly what TS measures.

Three contenders, all evaluated the same way:
  R0  documented rule       : representative = min candidate index (priority order)
  R1  deterministic rule    : hand-set weights from the sign of the mined deltas, NOT fitted
  R2  learned scorer        : logistic on SQL-form features, dialogue-level 5-fold CV
Compared against the full distribution of all 5040 fixed priority orders, because that free
parameter alone spans ~2pp on dev and any 'win' must clear it.
"""
import json, re, sys, os, itertools
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL = [0, 2, 3, 4, 5, 6, 7]
N = len(R)
NAMES = [c['name'] for c in R[0]['cands']]


def pick_cluster(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: return None
    return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return [int(s.count('select') > 1),                       # subquery      (-)
            int('distinct' in s),                             # DISTINCT      (+)
            int(s.count(' join ') >= 2),                      # >=2 joins     (+)
            int(bool(re.search(r'\bgroup by\b', s))),         # GROUP BY      (-)
            int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),  # agg  (-)
            int(bool(re.search(r'\bas t\d\b', s))),           # T1 aliases    (+)
            int(s.count(' join ')),
            int(bool(re.search(r'\border by\b', s))),
            int(bool(re.search(r'\blimit\b', s))),
            int(bool(re.search(r'\bwhere\b', s))),
            len(s) / 100.0]
W = np.array([-1, +1, +1, -1, -0.5, +0.5, 0, 0, 0, 0, 0], float)   # signs only, magnitudes fixed


def evaluate(rep_fn):
    ok = 0
    for r in R:
        mem = pick_cluster(r)
        i = POOL[0] if mem is None else rep_fn(r, mem)
        ok += r['cands'][i]['ts']
    return 100 * ok / N


# ---- ceiling (corrected: fallback turns counted) ----
ceil = 0
for r in R:
    mem = pick_cluster(r)
    ceil += r['cands'][POOL[0]]['ts'] if mem is None else any(r['cands'][i]['ts'] for i in mem)
r0 = evaluate(lambda r, m: min(m))
print(f'=== 7 候选池 ===')
print(f'  R0 文档规则(优先序)      QM-TS {r0:.2f}')
print(f'  完美簇内代表(上界)       QM-TS {100*ceil/N:.2f}   可争夺 {100*ceil/N - r0:+.2f}pp\n')

# ---- R1 deterministic ----
r1 = evaluate(lambda r, m: max(m, key=lambda i: (float(W @ form(r['cands'][i]['sql'])), -i)))
print(f'  R1 确定性规则(符号定权,未拟合)  QM-TS {r1:.2f}   (Δ {r1-r0:+.2f})')

# ---- R2 learned, dialogue-level CV ----
X, Y, G, K = [], [], [], []
for r in R:
    mem = pick_cluster(r)
    if mem is None or len(mem) < 2: continue
    for i in mem:
        X.append(form(r['cands'][i]['sql'])); Y.append(int(r['cands'][i]['ts']))
        G.append(r['dialog_id']); K.append((r['dialog_id'], r['turn_id'], i))
X = np.array(X, float); Y = np.array(Y); G = np.array(G)
sc = np.zeros(len(X))
for tr, te in GroupKFold(n_splits=5).split(X, Y, groups=G):
    m = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], Y[tr])
    sc[te] = m.decision_function(X[te])
S = {k: v for k, v in zip(K, sc)}
r2 = evaluate(lambda r, m: max(m, key=lambda i: (S.get((r['dialog_id'], r['turn_id'], i), -9e9), -i)))
print(f'  R2 学习式(逐对话5折CV)          QM-TS {r2:.2f}   (Δ {r2-r0:+.2f})')

# ---- the permutation null: all 5040 fixed priority orders ----
vals = []
for p in itertools.permutations(POOL):
    rank = {c: k for k, c in enumerate(p)}
    ok = 0
    for r in R:
        mem = pick_cluster(r)
        i = p[0] if mem is None else min(mem, key=lambda j: rank[j])
        ok += r['cands'][i]['ts']
    vals.append(100 * ok / N)
vals = np.array(vals)
print(f'\n=== 零假设:全部 {len(vals)} 种固定优先序的分布 ===')
print(f'  最小 {vals.min():.2f}  中位 {np.median(vals):.2f}  最大 {vals.max():.2f}')
for nm, v in [('R0 文档序', r0), ('R1 确定性', r1), ('R2 学习式', r2)]:
    pct = 100 * (vals < v).mean()
    print(f'  {nm:12s} {v:.2f}  超过 {pct:.1f}% 的随机优先序'
          f'{"  <-- 未超过最优优先序" if v <= vals.max() else "  <-- 超过全部优先序"}')
