#!/usr/bin/env python3
"""e081 step 31: does tightness actually reach the 101 turns where the correct answer is NOT in the
largest cluster? Globally size x tightness was neutral-to-negative, but the user's claim is specific:
a SMALL DENSE correct cluster should outrank a LARGE LOOSE wrong one. Test exactly that slice.
Also: official six metrics for the 7-candidate pool under the current best intra-cluster rule.
"""
import json, re, sys, os, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL8 = list(range(8)); POOL7 = [0, 2, 3, 4, 5, 6, 7]
_TK, _D = {}, {}


def tk(s):
    if s not in _TK:
        _TK[s] = re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|[<>=]+|\*|,|\(|\)", (s or '').lower())
    return _TK[s]


def ned(a, b):
    k = (a, b) if a <= b else (b, a)
    if k in _D: return _D[k]
    A, B = tk(a), tk(b)
    if not A and not B: _D[k] = 0.0; return 0.0
    prev = list(range(len(B)+1))
    for i, x in enumerate(A, 1):
        cur = [i]+[0]*len(B)
        for j, y in enumerate(B, 1):
            cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+(x != y))
        prev = cur
    _D[k] = prev[-1]/max(len(A), len(B)); return _D[k]


def clusters(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def tight(r, mem):
    if len(mem) < 2: return None
    return 1.0 - float(np.mean([ned(r['cands'][x]['sql'], r['cands'][y]['sql'])
                                for x, y in itertools.combinations(mem, 2)]))


# ---- the 101-turn slice ----
slice101 = []
for r in R:
    g = clusters(r, POOL8)
    if not g: continue
    big = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    corr = [i for i in POOL8 if r['cands'][i]['ts']]
    if corr and not any(i in big for i in corr):
        slice101.append((r, g, big, corr))
print(f'=== 正确答案不在最大簇的 {len(slice101)} 轮:紧密系数够得到吗 ===')
win = lose = na = 0
sz_big, sz_cor, t_big, t_cor = [], [], [], []
for r, g, big, corr in slice101:
    cs = {s_ for s_, m in g.items() if any(i in m for i in corr)}
    if not cs: na += 1; continue
    bt = tight(r, big); best_c = max(cs, key=lambda s_: len(g[s_]))
    ct = tight(r, g[best_c])
    sz_big.append(len(big)); sz_cor.append(len(g[best_c]))
    t_big.append(bt if bt is not None else 0.5); t_cor.append(ct if ct is not None else 0.5)
    sb = len(big) * (bt if bt is not None else 0.5)
    sc = len(g[best_c]) * (ct if ct is not None else 0.5)
    if sc > sb: win += 1
    elif sc < sb: lose += 1
    else: na += 1
n_ = win + lose + na
print(f'  错误(最大)簇: 平均规模 {np.mean(sz_big):.2f}  平均紧密 {np.mean(t_big):.3f}')
print(f'  正确簇      : 平均规模 {np.mean(sz_cor):.2f}  平均紧密 {np.mean(t_cor):.3f}')
print(f'  规模×紧密 能让正确簇反超: {win}/{n_} = {100*win/max(n_,1):.1f}%  '
      f'(反被拉开 {lose}, 持平 {na})')
print(f'  ⇒ 即使只看这 101 轮,反超率也只有 {100*win/max(n_,1):.1f}%;'
      f'而每反超 1 轮,全局要冒破坏"最大簇本来就对"的 845 轮的风险')

# how tight is a wrong cluster vs a correct one, ALL turns (not just the 101)?
tb, tc = [], []
for r in R:
    for s_, mem in clusters(r, POOL8).items():
        t = tight(r, mem)
        if t is None: continue
        (tc if any(r['cands'][i]['ts'] for i in mem) else tb).append((len(mem), t))
print(f'\n=== 全部多成员簇:含正确 {len(tc)} 个 / 不含正确 {len(tb)} 个 ===')
for lab, v in [('含正确的簇', tc), ('不含正确的簇', tb)]:
    a = np.array(v)
    print(f'  {lab:12s} 平均规模 {a[:,0].mean():.2f}  平均紧密 {a[:,1].mean():.3f}')
a1, a0 = np.array(tc), np.array(tb)
print('  --- 按簇规模分层看紧密系数(排除"大簇天然更紧"的混淆)---')
for k in range(2, 9):
    x = a1[a1[:, 0] == k]; y = a0[a0[:, 0] == k]
    if len(x) >= 10 and len(y) >= 10:
        print(f'    规模={k}: 含正确 {x[:,1].mean():.3f} (n={len(x)})  '
              f'不含正确 {y[:,1].mean():.3f} (n={len(y)})  差 {x[:,1].mean()-y[:,1].mean():+.3f}')
