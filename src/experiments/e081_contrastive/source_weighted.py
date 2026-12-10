#!/usr/bin/env python3
"""e081 step 35: Q1/Q2/Q3 - is the wrong big cluster a RETRIEVAL-CHANNEL pile-up, and does
source-independence weighting fix it?

Q1 On the 101 turns where the correct answer is not in the largest cluster, report the CHANNEL
   composition of the wrong (largest) cluster and of the correct cluster.
Q2 Keep only the best retrieval candidate (e055) and re-run the full best selection rule.
Q3 Effective-size voting: within one channel the 1st candidate counts 1 vote, the k-th counts
   `discount` (ablated). Clusters are ranked by EFFECTIVE size; the intra-cluster rule is unchanged.

Channels:  R retrieval (e055,e054,e056,e057) | N no-think (e005,e007)
           I iso-retrieval+reasoning (e020)  | L NL-only (NL)
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL8 = list(range(8))
CH = {0: 'R', 1: 'R', 2: 'R', 3: 'R', 4: 'N', 5: 'N', 6: 'I', 7: 'L'}
NAME = {0: 'e055', 1: 'e054', 2: 'e056', 3: 'e057', 4: 'e005', 5: 'e007', 6: 'e020', 7: 'NL'}
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}


def cols(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def clusters(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def eff_size(mem, disc):
    """1 vote for the first candidate of each channel, `disc` for each further one"""
    c = Counter(CH[i] for i in mem)
    return sum(1 + disc*(v-1) for v in c.values())


def intra(r, mem):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else:
        lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def pick(r, pool, disc=None):
    g = clusters(r, pool)
    if not g: return pool[0]
    if disc is None:
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    else:
        mem = g[max(g, key=lambda s: (eff_size(g[s], disc), len(g[s]), -min(g[s])))]
    return intra(r, mem)


# ================= Q1: channel composition on the 101 turns =================
s101 = []
for r in R:
    g = clusters(r, POOL8)
    if not g: continue
    big = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    corr = [i for i in POOL8 if r['cands'][i]['ts']]
    if corr and not any(i in big for i in corr):
        cs = [s_ for s_, m in g.items() if any(i in m for i in corr)]
        if not cs: continue          # correct candidate failed to execute -> no cluster of its own
        s101.append((r, g, big, max(cs, key=lambda s_: len(g[s_]))))
print(f'=== Q1:正确答案不在最大簇的 {len(s101)} 轮 —— 来源构成 ===')
wb, wc = Counter(), Counter()
nb, nc = Counter(), Counter()
allR = 0
for r, g, big, cs in s101:
    for i in big: wb[CH[i]] += 1; nb[NAME[i]] += 1
    for i in g[cs]: wc[CH[i]] += 1; nc[NAME[i]] += 1
    if all(CH[i] == 'R' for i in big) and len(big) >= 2: allR += 1
tb, tc = sum(wb.values()), sum(wc.values())
print(f'  {"通道":28s} {"错误(最大)簇":>14s} {"正确簇":>12s}')
for ch, lab in [('R', 'R 检索类 (e055/054/056/057)'), ('N', 'N no-think (e005/e007)'),
                ('I', 'I 同构检索+推理 (e020)'), ('L', 'L 仅问句 (NL)')]:
    print(f'  {lab:28s} {wb[ch]:6d} ({100*wb[ch]/max(tb,1):4.1f}%) {wc[ch]:6d} ({100*wc[ch]/max(tc,1):4.1f}%)')
print(f'  平均簇规模: 错误簇 {tb/len(s101):.2f} / 正确簇 {tc/len(s101):.2f}')
print(f'  **纯检索类构成的错误大簇: {allR} 轮 ({100*allR/len(s101):.1f}%)**')
print(f'\n  错误簇成员分布: ' + ' '.join(f'{k}={v}' for k, v in nb.most_common()))
print(f'  正确簇成员分布: ' + ' '.join(f'{k}={v}' for k, v in nc.most_common()))

# baseline: same composition over ALL turns, to see if R is over-represented specifically here
ab = Counter()
for r in R:
    g = clusters(r, POOL8)
    if not g: continue
    for i in g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]: ab[CH[i]] += 1
ta = sum(ab.values())
print(f'\n  对照(全部 1203 轮的最大簇构成): ' +
      '  '.join(f'{c}={100*ab[c]/ta:.1f}%' for c in 'RNIL'))

# ================= Q2/Q3 =================
def ev(pool, disc=None):
    return np.array([r['cands'][pick(r, pool, disc)]['ts'] for r in R], int)


base = ev(POOL8)
print(f'\n=== Q2/Q3(基线 = 8候选 + 列名多数票 + 形式 = {100*base.mean():.2f})===')


def rep(nm, v):
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:34s} QM-TS {100*v.mean():6.2f} (Δ {100*(v.mean()-base.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')


print('  --- Q2: 检索类只留 e055 ---')
rep('5候选 [e055,e005,e007,e020,NL]', ev([0, 4, 5, 6, 7]))
rep('6候选 [e055,e057,e005,e007,e020,NL]', ev([0, 3, 4, 5, 6, 7]))
print('  --- Q3: 来源独立性加权(8 候选全留,只改计票)---')
for d in [1.0, 0.7, 0.5, 0.4, 0.3, 0.2, 0.0]:
    rep(f'同通道第2+个候选计 {d:.1f} 票', ev(POOL8, disc=d))
