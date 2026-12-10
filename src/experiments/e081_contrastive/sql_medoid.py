#!/usr/bin/env python3
"""e081 step 27: the geometry says correct and wrong candidates inside one result-cluster form TWO
TIGHT, WELL-SEPARATED groups (intra 0.064 / 0.129, inter 0.470 normalised edit distance). If the
separation is that clean, an SQL-text medoid should land on whichever group is larger. Test whether
that beats the current rule - and, decisively, whether the LARGER group is the correct one.
"""
import json, re, sys, os
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_TK = {}


def tk(s):
    if s not in _TK:
        _TK[s] = re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|[<>=]+|\*|,|\(|\)", (s or '').lower())
    return _TK[s]


_D = {}
def ned(a, b):
    k = (a, b) if a <= b else (b, a)
    if k in _D: return _D[k]
    A, B = tk(a), tk(b)
    if not A and not B: _D[k] = 0.0; return 0.0
    prev = list(range(len(B) + 1))
    for i, x in enumerate(A, 1):
        cur = [i] + [0]*len(B)
        for j, y in enumerate(B, 1):
            cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+(x != y))
        prev = cur
    _D[k] = prev[-1] / max(len(A), len(B))
    return _D[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


_C = {}
def cols(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def cl(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def bigmem(r):
    g = cl(r)
    return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else []


# ---- decisive check: inside a MIXED cluster, is the larger SQL-group the correct one? ----
big_is_right = big_is_wrong = tie = 0
for r in R:
    mem = bigmem(r)
    ok = [i for i in mem if r['cands'][i]['ts']]; bad = [i for i in mem if not r['cands'][i]['ts']]
    if not ok or not bad: continue
    if len(ok) > len(bad): big_is_right += 1
    elif len(ok) < len(bad): big_is_wrong += 1
    else: tie += 1
tot = big_is_right + big_is_wrong + tie
print(f'=== 混合簇内({tot} 轮):SQL 两组中较大的一组是对的吗 ===')
print(f'  正确组更大 {big_is_right:3d} ({100*big_is_right/max(tot,1):.1f}%)')
print(f'  错误组更大 {big_is_wrong:3d} ({100*big_is_wrong/max(tot,1):.1f}%)')
print(f'  两组等大   {tie:3d} ({100*tie/max(tot,1):.1f}%)')
print(f'  => SQL 文本 medoid 的期望命中率上限 ≈ {100*(big_is_right+tie*0.5)/max(tot,1):.1f}%')


def run(nm, rep):
    v = np.array([r['cands'][rep(r)]['ts'] for r in R], int)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:34s} QM-TS {100*v.mean():7.2f} (Δ {100*(v.mean()-base.mean()):+6.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
    return v


def naive(r):
    mem = bigmem(r)
    return min(mem) if mem else 0


base = np.array([r['cands'][naive(r)]['ts'] for r in R], int)
print(f'\n=== 端到端(朴素基线 {100*base.mean():.2f})===')


def colmaj(r, mem):
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) < 2: return mem
    c = Counter(C[i] for i in lv)
    top = max(c.items(), key=lambda kv: kv[1])[0]
    return [i for i in lv if C[i] == top] or mem


def mk(use_sqlmedoid, use_colmaj):
    def rep(r):
        mem = bigmem(r)
        if not mem: return 0
        if len(mem) < 2: return min(mem)
        live = list(mem)
        if use_colmaj: live = colmaj(r, live)
        if use_sqlmedoid and len(live) > 1:
            def tot_(i): return sum(ned(r['cands'][i]['sql'], r['cands'][j]['sql'])
                                    for j in live if j != i)
            bs = min(tot_(i) for i in live)
            live = [i for i in live if abs(tot_(i)-bs) < 1e-9] or live
        return max(live, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
    return rep


run('仅 SQL文本 medoid + 形式', mk(True, False))
run('列名多数票 + 形式(当前最优)', mk(False, True))
run('列名多数票 → SQL medoid → 形式', mk(True, True))
