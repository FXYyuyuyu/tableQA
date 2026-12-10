#!/usr/bin/env python3
"""e081 step 37 (Q3): prune the retrieval channel by ERROR-CLUSTER RATIO rather than by standalone
accuracy. On the 91 turns where the correct answer misses the largest cluster, each candidate's
wrong-cluster / correct-cluster appearance ratio is: e055 8.4, e056 5.1, e054 4.6, e020 2.7,
e057 2.6, NL 2.1, e005 1.0, e007 0.9 - i.e. the STRONGEST single candidate (e055, 66.67 standalone)
is the biggest contributor to wrong majority clusters.

Tests every single/double removal under the CURRENT BEST rule (largest cluster -> column-name
majority -> form), plus a cost view. NOTE: the ratio itself was measured on dev, so pruning by it is
dev-fitted; the removals are reported for all candidates so the ranking can be judged, not cherry-picked.
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL8 = list(range(8))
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


def pick(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: return pool[0]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def ev(pool):
    v = np.array([r['cands'][pick(r, pool)]['ts'] for r in R], int)
    orc = np.mean([any(r['cands'][i]['ts'] for i in pool) for r in R])
    return v, 100*orc


base, base_or = ev(POOL8)
print(f'=== 基线 8 候选 + 最优规则: QM-TS {100*base.mean():.2f}  oracle {base_or:.2f} ===\n')


def rep(nm, pool):
    v, orc = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:32s} n={len(pool)} QM-TS {100*v.mean():6.2f} '
          f'(Δ{100*(v.mean()-base.mean()):+5.2f}) oracle {orc:5.2f} 赢{w:3d}/输{l:3d} '
          f'χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
    return v.mean()


print('--- 单个移除(按错误簇比值从高到低)---')
for i in [0, 2, 1, 6, 3, 7, 4, 5]:
    rep(f'去 {NAME[i]}(比值 {[8.4,4.6,5.1,2.6,1.0,0.9,2.7,2.1][i]})', [j for j in POOL8 if j != i])
print('\n--- 移除比值最高的两个 / 三个 ---')
rep('去 e055+e056', [j for j in POOL8 if j not in (0, 2)])
rep('去 e055+e056+e054', [j for j in POOL8 if j not in (0, 2, 1)])
rep('检索类只留 e057(比值最低)', [3, 4, 5, 6, 7])
print('\n--- 成本视角:每候选的边际 QM-TS ---')
print(f'  {"池子":32s} {"n":>2s} {"QM-TS":>7s} {"每候选":>7s}')
for nm, pool in [('8 候选(全)', POOL8), ('7 候选 去e055', [j for j in POOL8 if j != 0]),
                 ('7 候选 去e054', [j for j in POOL8 if j != 1]),
                 ('6 候选 去e055+e056', [j for j in POOL8 if j not in (0, 2)]),
                 ('5 候选 检索留e057', [3, 4, 5, 6, 7]),
                 ('4 候选 无检索类', [4, 5, 6, 7])]:
    v, _ = ev(pool)
    print(f'  {nm:32s} {len(pool):2d} {100*v.mean():7.2f} {100*v.mean()/len(pool):7.2f}')
