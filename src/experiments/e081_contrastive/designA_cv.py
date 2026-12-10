#!/usr/bin/env python3
"""e081 step 11: is design A's R1 real? Two hardenings.
  (1) OUT-OF-FOLD signs: the rule's feature SIGNS are re-derived on 4/5 of dialogues and applied to
      the held-out 5th, so nothing about the test dialogues informs the rule.
  (2) McNemar on R0 vs R1 over the turns where they differ.
"""
import json, re, sys, os
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from sklearn.model_selection import GroupKFold

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL = [0, 2, 3, 4, 5, 6, 7]; N = len(R)
FN = ['子查询', 'DISTINCT', 'join>=2', 'GROUP BY', '聚合', 'T1别名']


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


def signs_from(turns):
    """derive each feature's sign from mixed clusters in the given turns only"""
    acc = np.zeros((6, 4))   # ok_with, n_with, ok_wo, n_wo
    for r in turns:
        mem = pick_cluster(r)
        if mem is None or len(mem) < 2: continue
        if all(r['cands'][i]['ts'] for i in mem) or not any(r['cands'][i]['ts'] for i in mem):
            continue
        for i in mem:
            f = form(r['cands'][i]['sql']); ok = r['cands'][i]['ts']
            for j in range(6):
                if f[j]: acc[j, 0] += ok; acc[j, 1] += 1
                else: acc[j, 2] += ok; acc[j, 3] += 1
    w = np.zeros(6)
    for j in range(6):
        if acc[j, 1] >= 10 and acc[j, 3] >= 10:
            w[j] = np.sign(acc[j, 0]/acc[j, 1] - acc[j, 2]/acc[j, 3])
    return w


dlgs = sorted({r['dialog_id'] for r in R})
gi = np.array([dlgs.index(r['dialog_id']) for r in R])
r0v = np.zeros(N, int); r1v = np.zeros(N, int)
signlog = []
for tr, te in GroupKFold(n_splits=5).split(np.zeros(N), np.zeros(N), groups=gi):
    w = signs_from([R[i] for i in tr]); signlog.append(w.copy())
    for i in te:
        r = R[i]; mem = pick_cluster(r)
        if mem is None:
            r0v[i] = r1v[i] = r['cands'][POOL[0]]['ts']; continue
        r0v[i] = r['cands'][min(mem)]['ts']
        b = max(mem, key=lambda j: (float(w @ form(r['cands'][j]['sql'])), -j))
        r1v[i] = r['cands'][b]['ts']
print('=== 各折在训练侧独立导出的特征符号(应稳定)===')
print(f'  {"特征":10s} ' + ' '.join(f'fold{k}' for k in range(5)))
for j, nm in enumerate(FN):
    print(f'  {nm:10s} ' + ' '.join(f'{signlog[k][j]:+5.0f}' for k in range(5)))

a, b = int(r0v.sum()), int(r1v.sum())
wb = int(((r1v == 1) & (r0v == 0)).sum()); wa = int(((r0v == 1) & (r1v == 0)).sum())
chi = (wb - wa) ** 2 / max(wb + wa, 1)
print(f'\n=== 折外(无窥视)结果 ===')
print(f'  R0 文档优先序   QM-TS {100*a/N:.2f}')
print(f'  R1 形式规则     QM-TS {100*b/N:.2f}   (Δ {100*(b-a)/N:+.2f})')
print(f'  R1赢 {wb} 轮 / R0赢 {wa} 轮   McNemar χ²={chi:.2f} '
      f'({"SIG p<0.05" if chi > 3.84 else "不显著"})')
