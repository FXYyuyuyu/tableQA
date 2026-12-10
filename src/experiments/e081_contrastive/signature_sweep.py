#!/usr/bin/env python3
"""e081 step 23: what ELSE does the execution signature throw away?

The signature is (sorted rows, n_cols). Column NAMES were one discarded dimension and harvesting it
gave +0.67 on all six metrics. Systematically enumerate the rest and test each:

  D1 column names (set)            - harvested
  D2 column name ORDER (tuple)     - untested (medoid used a SET)
  D3 ROW ORDER (rows are sorted!)  - untested; ORDER BY is invisible to the current signature
  D4 column TYPE profile           - untested
  D5 NULL / empty-string pattern   - untested

Two ways to use each: (a) make the level-1 clustering signature finer (risk: smaller clusters =
weaker consensus), (b) keep the coarse clustering and refine INSIDE the cluster (the design that
worked). Both are measured.
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


NUM = re.compile(r'-?\d+(?:\.\d+)?$')
_E = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        if e.status != 'ok':
            _E[k] = None
        else:
            cols = tuple(c.lower() for c in e.columns)
            rows = e.rows
            tp = tuple('n' if all(NUM.match(r[i]) for r in rows[:60] if r[i] != '') and rows else 't'
                       for i in range(len(cols)))
            nulls = tuple(sum(1 for r in rows if r[i] == '') for i in range(len(cols)))
            _E[k] = {'rows_sorted': tuple(sorted(rows)), 'rows_order': tuple(rows),
                     'ncol': len(cols), 'cols_set': frozenset(cols), 'cols_tuple': cols,
                     'types': tp, 'nulls': nulls, 'n': len(rows)}
    return _E[k]


DIMS = {
    'D1 列名(集合)':   lambda e: e['cols_set'],
    'D2 列名(有序)':   lambda e: e['cols_tuple'],
    'D3 行序':        lambda e: e['rows_order'],
    'D4 列类型剖面':    lambda e: e['types'],
    'D5 空值模式':     lambda e: e['nulls'],
}

# ---------- how much variation does each discarded dimension actually carry? ----------
print('=== 各被丢弃维度在"当前簇内"的变异率(1529 个多成员簇)===')
var = Counter(); tot = 0
for r in R:
    g = defaultdict(list); db = r['db_id']
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    for s_, mem in g.items():
        if len(mem) < 2: continue
        E = [ex(r['cands'][i]['sql'], db) for i in mem]
        E = [e for e in E if e]
        if len(E) < 2: continue
        tot += 1
        for nm, fn in DIMS.items():
            if any(fn(e) != fn(E[0]) for e in E): var[nm] += 1
for nm in DIMS:
    print(f'  {nm:16s} 簇内有差异 {var[nm]:5d}/{tot} = {100*var[nm]/max(tot,1):5.1f}%')

# ---------- (a) finer level-1 signature ----------
def cluster(r, key):
    g = defaultdict(list); db = r['db_id']
    for i in POOL:
        e = ex(r['cands'][i]['sql'], db)
        if e is None or e['n'] == 0: continue
        g[key(e)].append(i)
    return g


def pick(r, key, refine=None):
    g = cluster(r, key)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if refine is None or len(mem) < 2: return min(mem)
    return refine(r, mem)


BASE_KEY = lambda e: (e['rows_sorted'], e['ncol'])
base_v = np.array([r['cands'][pick(r, BASE_KEY)]['ts'] for r in R], int)
print(f'\n=== (a) 把维度加进 level-1 聚类签名(基线 {100*base_v.mean():.2f})===')
print(f'  {"签名":30s} {"QM-TS":>7s} {"Δ":>7s} {"平均簇规模":>10s}')
def avgsz(key):
    tot_ = n_ = 0
    for r in R:
        g = cluster(r, key)
        if g:
            tot_ += max(len(v) for v in g.values()); n_ += 1
    return tot_/max(n_, 1)
print(f'  {"当前(行集,列数)":30s} {100*base_v.mean():7.2f} {0:+7.2f} {avgsz(BASE_KEY):10.2f}')
for nm, fn in DIMS.items():
    key = (lambda f: (lambda e: (e['rows_sorted'], e['ncol'], f(e))))(fn)
    v = np.array([r['cands'][pick(r, key)]['ts'] for r in R], int)
    print(f'  {"+ "+nm:30s} {100*v.mean():7.2f} {100*(v.mean()-base_v.mean()):+7.2f} {avgsz(key):10.2f}')

# ---------- (b) refine INSIDE the coarse cluster (the design that works) ----------
def jac(a, b): return len(set(a) & set(b)) / max(len(set(a) | set(b)), 1) if (a or b) else 0.0


def medoid_on(fn, hard=False):
    def rf(r, mem):
        db = r['db_id']; E = {i: ex(r['cands'][i]['sql'], db) for i in mem}
        live = [i for i in mem if E[i]]
        if len(live) < 2: return min(mem)
        if hard:      # majority vote on the exact value of the dimension
            c = Counter(fn(E[i]) for i in live)
            best = max(c.items(), key=lambda kv: kv[1])[0]
            cands = [i for i in live if fn(E[i]) == best]
            return max(cands, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
        def tot_(i): return sum(jac(fn(E[i]), fn(E[j])) for j in live if j != i)
        return max(live, key=lambda i: (tot_(i), float(SIGN @ form(r['cands'][i]['sql'])), -i))
    return rf


def form_only(r, mem):
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


print(f'\n=== (b) 保持粗聚类,簇内按维度精化(均以形式规则打破平局)===')
print(f'  {"簇内精化准则":34s} {"QM-TS":>7s} {"Δ":>7s} {"赢":>4s} {"输":>4s} {"χ²":>6s}')
def rep(nm, rf):
    v = np.array([r['cands'][pick(r, BASE_KEY, rf)]['ts'] for r in R], int)
    w = int(((v == 1) & (base_v == 0)).sum()); l = int(((base_v == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:34s} {100*v.mean():7.2f} {100*(v.mean()-base_v.mean()):+7.2f} {w:4d} {l:4d} '
          f'{chi:6.2f}{" SIG" if chi > 3.84 else ""}')
    return v
rep('仅形式规则(设计A)', form_only)
for nm, fn in DIMS.items():
    rep(f'{nm} medoid + 形式', medoid_on(fn))
    rep(f'{nm} 多数票 + 形式', medoid_on(fn, hard=True))
