#!/usr/bin/env python3
"""e081 step 30: cluster-level confidence beyond raw size.

Q3(new) tightness: step 26 showed correct candidates sit 0.064 apart while wrong ones sit 0.129
        apart (normalised token edit distance). If correct clusters are genuinely tighter, then
        confidence = size x tightness could let a small dense correct cluster outrank a large loose
        wrong one.
Q4(new) continuity: multi-turn edits are incremental, so the correct cluster should look more like
        the PREVIOUS turn's committed SQL / result. Gated to near-ties (top-two size gap <= k) so it
        only fires on the hard cases.

Measures DISCRIMINATIVE POWER first (does the signal separate correct-containing clusters from the
rest?), then the end-to-end rule. Discrimination is measured per-turn over cluster pairs, so it is
immune to the base-rate trap.
"""
import json, re, sys, os, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL8 = list(range(8)); POOL7 = [0, 2, 3, 4, 5, 6, 7]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_TK, _D, _C, _RW = {}, {}, {}, {}


def tk(s):
    if s not in _TK:
        _TK[s] = re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|[<>=]+|\*|,|\(|\)", (s or '').lower())
    return _TK[s]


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
    _D[k] = prev[-1]/max(len(A), len(B)); return _D[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def cols(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def rows(sql, db):
    k = (db, sql)
    if k not in _RW:
        e = executor.run(sql or '', db)
        _RW[k] = None if e.status != 'ok' else frozenset(e.rows)
    return _RW[k]


def jac(a, b): return len(a & b)/max(len(a | b), 1) if (a or b) else 0.0


def clusters(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def tightness(r, mem):
    """1 - mean pairwise SQL edit distance inside the cluster; singletons -> None"""
    if len(mem) < 2: return None
    ds = [ned(r['cands'][x]['sql'], r['cands'][y]['sql']) for x, y in itertools.combinations(mem, 2)]
    return 1.0 - float(np.mean(ds))


by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r


def prev_pick(r, pool):
    p = by[r['dialog_id']].get(r['turn_id'] - 1)
    if not p: return None
    g = clusters(p, pool)
    if not g: return None
    return p['cands'][min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))])]['sql']


# ================= 1. discriminative power, per-turn over cluster pairs =================
print('=== 簇级信号的判别力(轮内"含正确簇 vs 不含正确簇"配对 AUC,0.500=零信息)===')
sig_acc = defaultdict(lambda: [0.0, 0])
for r in R:
    g = clusters(r, POOL8)
    if len(g) < 2: continue
    ps = prev_pick(r, POOL8); db = r['db_id']
    pr = rows(ps, db) if ps else None
    info = {}
    for s_, mem in g.items():
        t = tightness(r, mem)
        rep = min(mem)
        cr = rows(r['cands'][rep]['sql'], db)
        info[s_] = {
            '簇规模': float(len(mem)),
            '紧密系数(有多成员时)': t if t is not None else 0.5,
            '规模×紧密': len(mem) * (t if t is not None else 0.5),
            '与前轮SQL编辑相似': (1 - ned(ps, r['cands'][rep]['sql'])) if ps else 0.5,
            '与前轮结果Jaccard': (jac(pr, cr) if (pr is not None and cr is not None) else 0.5),
            '是否单例(负)': -float(len(mem) == 1),
        }
    good = [s_ for s_, mem in g.items() if any(r['cands'][i]['ts'] for i in mem)]
    bad = [s_ for s_ in g if s_ not in good]
    for a in good:
        for b in bad:
            for k in info[a]:
                va, vb = info[a][k], info[b][k]
                sig_acc[k][0] += 1.0 if va > vb else (0.5 if va == vb else 0.0)
                sig_acc[k][1] += 1
for k, (h, n_) in sorted(sig_acc.items(), key=lambda x: -abs(x[1][0]/max(x[1][1], 1)-0.5)):
    a = h/max(n_, 1)
    st = ' ***' if abs(a-0.5) > 0.05 else (' *' if abs(a-0.5) > 0.02 else '')
    print(f'  {k:24s} {a:7.3f}  (n={n_}){st}')

# ================= 2. end-to-end rules =================
def build(pool, mode, gap=None, alpha=1.0):
    def pick(r):
        g = clusters(r, pool)
        if not g: return pool[0]
        sizes = {s_: len(m) for s_, m in g.items()}
        order = sorted(g, key=lambda s_: (-sizes[s_], min(g[s_])))
        chosen = order[0]
        if mode == 'tight':
            sc = {}
            for s_, mem in g.items():
                t = tightness(r, mem)
                sc[s_] = sizes[s_] * ((t if t is not None else 0.5) ** alpha)
            chosen = max(g, key=lambda s_: (sc[s_], -min(g[s_])))
        elif mode in ('prev_sql', 'prev_res'):
            if len(order) >= 2 and gap is not None and sizes[order[0]] - sizes[order[1]] > gap:
                chosen = order[0]                       # not a near-tie: do not intervene
            else:
                ps = prev_pick(r, pool); db = r['db_id']
                if ps is None: chosen = order[0]
                else:
                    pr = rows(ps, db) if mode == 'prev_res' else None
                    def sc(s_):
                        rep = min(g[s_])
                        if mode == 'prev_sql': return 1 - ned(ps, r['cands'][rep]['sql'])
                        cr = rows(r['cands'][rep]['sql'], db)
                        return jac(pr, cr) if (pr is not None and cr is not None) else 0.0
                    cand = order[:2] if gap is not None else order
                    chosen = max(cand, key=lambda s_: (sc(s_), sizes[s_], -min(g[s_])))
        mem = g[chosen]
        if len(mem) < 2: return min(mem)
        db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
        lv = [i for i in mem if C[i] is not None]
        if len(lv) >= 2:
            c = Counter(C[i] for i in lv)
            mem = [i for i in lv if C[i] == max(c.items(), key=lambda kv: kv[1])[0]] or mem
        return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
    return pick


def ev(pool, pick):
    return np.array([r['cands'][pick(r)]['ts'] for r in R], int)


for pool, lab in [(POOL8, '8 候选'), (POOL7, '7 候选(去 e054)')]:
    naive = ev(pool, lambda r, p=pool: (lambda g: min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else p[0])(clusters(r, p)))
    cur = ev(pool, build(pool, 'none'))
    print(f'\n=== {lab}(朴素 {100*naive.mean():.2f} / 当前最优规则 {100*cur.mean():.2f})===')
    def rep(nm, v):
        w = int(((v == 1) & (cur == 0)).sum()); l = int(((cur == 1) & (v == 0)).sum())
        chi = (w-l)**2/max(w+l, 1)
        print(f'  {nm:32s} QM-TS {100*v.mean():7.2f} (Δvs当前 {100*(v.mean()-cur.mean()):+6.2f}) '
              f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
    for al in [1.0, 2.0, 4.0]:
        rep(f'规模×紧密^{al:g}', ev(pool, build(pool, 'tight', alpha=al)))
    for gp in [0, 1, 2, 99]:
        rep(f'前轮SQL相似 (gap<={gp})', ev(pool, build(pool, 'prev_sql', gap=gp)))
    for gp in [0, 1, 2, 99]:
        rep(f'前轮结果相似 (gap<={gp})', ev(pool, build(pool, 'prev_res', gap=gp)))
