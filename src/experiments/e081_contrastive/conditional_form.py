#!/usr/bin/env python3
"""e081 step 28: Q3 - condition the form rule on question type instead of applying it globally.

The form rule (subquery -1 / DISTINCT +1 / join>=2 +1 / GROUP BY -1 / agg -1 / T1-alias +1) is a
GLOBAL preference and is noisy (13 wins / 8 losses). Early text-to-SQL work used global structural
heuristics and found them unstable; later work conditioned them on question type/complexity. Test
that here: derive each feature's sign PER CONDITION, out-of-fold by dialogue, and compare.

Reports the per-condition sample sizes first, because the intra-cluster surface is small and
conditioning splits it further - if the cells are too thin the design cannot work regardless of merit.
"""
import json, re, sys, os
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from sklearn.model_selection import GroupKFold
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))
FN = ['子查询', 'DISTINCT', 'join>=2', 'GROUP BY', '聚合', 'T1别名']
GLOBAL = np.array([-1, 1, 1, -1, -1, 1], float)
_DEDUP = re.compile(r'\b(different|distinct|unique|各(不)?相同|不同的)\b', re.I)
_NEST = re.compile(r'\b(also|not in|other than|except|as well|who (are|do) not|never)\b', re.I)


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


def colmaj(r, mem):
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) < 2: return mem
    c = Counter(C[i] for i in lv)
    return [i for i in lv if C[i] == max(c.items(), key=lambda kv: kv[1])[0]] or mem


SCHEMES = {
    '问句算子(classify_op)': lambda r: classify_op(r['question']),
    '是否多表join':          lambda r: 'join' if any(' join ' in (r['cands'][i]['sql'] or '').lower()
                                                    for i in POOL) else 'nojoin',
    '问句有去重线索':          lambda r: 'dedup' if _DEDUP.search(r['question'] or '') else 'plain',
    '问句有嵌套线索':          lambda r: 'nest' if _NEST.search(r['question'] or '') else 'plain',
    '轮深(0 / >0)':         lambda r: 'first' if r['turn_id'] == 0 else 'follow',
}

# ---- 1. how much data does each condition actually have? ----
print('=== 各条件下"簇内对错混合"的样本量(这是唯一能学符号的面)===')
mixed = []
for r in R:
    mem = bigmem(r)
    if not mem or len(mem) < 2: continue
    ok = [i for i in mem if r['cands'][i]['ts']]
    if ok and len(ok) < len(mem): mixed.append(r)
print(f'  被选簇内对错混合总计 {len(mixed)} 轮 / {N}')
for nm, fn in SCHEMES.items():
    c = Counter(fn(r) for r in mixed)
    print(f'  {nm:22s} ' + '  '.join(f'{k}={v}' for k, v in c.most_common()))

# broader surface for sign learning: ALL clusters with mixed correctness, not just the picked one
allmixed = []
for r in R:
    for s_, mem in cl(r).items():
        if len(mem) < 2: continue
        ok = [i for i in mem if r['cands'][i]['ts']]
        if ok and len(ok) < len(mem): allmixed.append((r, mem))
print(f'\n  用于学符号的更宽的面(全部混合簇,不限被选簇): {len(allmixed)} 个簇')


def signs(pairs, cond_fn=None, cond_val=None, minn=8):
    acc = np.zeros((6, 4))
    for r, mem in pairs:
        if cond_fn is not None and cond_fn(r) != cond_val: continue
        for i in mem:
            f = form(r['cands'][i]['sql']); ok = r['cands'][i]['ts']
            for j in range(6):
                if f[j]: acc[j, 0] += ok; acc[j, 1] += 1
                else: acc[j, 2] += ok; acc[j, 3] += 1
    w = np.zeros(6)
    for j in range(6):
        if acc[j, 1] >= minn and acc[j, 3] >= minn:
            w[j] = np.sign(acc[j, 0]/acc[j, 1] - acc[j, 2]/acc[j, 3])
    return w


dl = sorted({r['dialog_id'] for r in R})
gi = np.array([dl.index(r['dialog_id']) for r in R])


def evaluate(weight_of):
    v = np.zeros(N, int)
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(N), np.zeros(N), groups=gi):
        trs = set(tr)
        sub = [(r, m) for k, (r, m) in enumerate(allmixed)
               if any(gi[j] == dl.index(r['dialog_id']) for j in [0]) ]
        sub = [(r, m) for (r, m) in allmixed if dl.index(r['dialog_id']) in {gi[j] for j in tr}]
        W = weight_of(sub)
        for i in te:
            r = R[i]; mem = bigmem(r)
            if not mem: v[i] = r['cands'][0]['ts']; continue
            live = colmaj(r, mem) if len(mem) > 1 else mem
            w = W(r) if callable(W) else W
            v[i] = r['cands'][max(live, key=lambda j: (float(w @ form(r['cands'][j]['sql'])), -j))]['ts']
    return v


base = np.zeros(N, int)
for i, r in enumerate(R):
    mem = bigmem(r)
    base[i] = r['cands'][min(mem) if mem else 0]['ts']
glob = evaluate(lambda sub: GLOBAL)
print(f'\n=== 折外对比(全部先过"列名多数票")===')


def rep(nm, v):
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:30s} QM-TS {100*v.mean():7.2f} (Δ {100*(v.mean()-base.mean()):+6.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')


rep('全局形式规则(当前)', glob)
for nm, fn in SCHEMES.items():
    def make(sub, fn=fn):
        vals = {fn(r) for r, _ in sub}
        tab = {v: signs(sub, fn, v) for v in vals}
        fb = signs(sub)
        return lambda r: tab.get(fn(r), fb) if np.any(tab.get(fn(r), np.zeros(6))) else fb
    rep(f'条件化:{nm}', evaluate(make))
