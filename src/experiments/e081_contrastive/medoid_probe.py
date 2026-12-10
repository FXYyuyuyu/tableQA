#!/usr/bin/env python3
"""e081 step 21: is the +0.42 two-stage medoid real, and what is it actually measuring?

Cluster membership is defined by (sorted rows, n_cols), so rows and values are IDENTICAL for all
members of a cluster by construction - the medoid can only be discriminating on COLUMN NAMES, which
are not part of the signature. Verify that, then stress the result: component-wise variants,
bootstrap CI over dialogues, and combination with design A's form rule.
"""
import json, os, re, sys, random
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))
_EX = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else {
            'rows': frozenset(e.rows), 'cols': tuple(c.lower() for c in e.columns),
            'vals': frozenset(v.lower() for row in e.rows[:400] for v in row if v != '')}
    return _EX[k]


def jac(a, b): return len(set(a) & set(b)) / max(len(set(a) | set(b)), 1) if (a or b) else 0.0


def naive(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g, (min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0)


# ---- 0. verify rows/vals are constant within a cluster ----
same_rows = same_vals = diff_cols = tot = 0
for r in R:
    g, _ = naive(r); db = r['db_id']
    for s_, mem in g.items():
        if len(mem) < 2: continue
        E = [ex(r['cands'][i]['sql'], db) for i in mem]
        E = [e for e in E if e]
        if len(E) < 2: continue
        tot += 1
        same_rows += all(e['rows'] == E[0]['rows'] for e in E)
        same_vals += all(e['vals'] == E[0]['vals'] for e in E)
        diff_cols += any(e['cols'] != E[0]['cols'] for e in E)
print(f'=== 簇内一致性检查({tot} 个多成员簇)===')
print(f'  行集完全相同 {same_rows}/{tot} = {100*same_rows/max(tot,1):.1f}%')
print(f'  值集完全相同 {same_vals}/{tot} = {100*same_vals/max(tot,1):.1f}%')
print(f'  列名有差异   {diff_cols}/{tot} = {100*diff_cols/max(tot,1):.1f}%  ← medoid 唯一能看到的东西')

SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def make(mode):
    def rep(r):
        g, nv = naive(r)
        if not g: return nv
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) < 2: return nv
        db = r['db_id']; E = {i: ex(r['cands'][i]['sql'], db) for i in mem}
        live = [i for i in mem if E[i]]
        if len(live) < 2: return nv
        if mode == 'form':
            return max(live, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
        def tot_(i):
            acc = 0.0
            for j in live:
                if i == j: continue
                if mode == 'col': acc += jac(E[i]['cols'], E[j]['cols'])
                elif mode == 'row': acc += jac(E[i]['rows'], E[j]['rows'])
                elif mode == 'val': acc += jac(E[i]['vals'], E[j]['vals'])
                else: acc += (jac(E[i]['rows'], E[j]['rows']) + jac(E[i]['vals'], E[j]['vals'])
                              + jac(E[i]['cols'], E[j]['cols'])) / 3
            return acc
        if mode == 'col+form':
            return max(live, key=lambda i: (tot_(i), float(SIGN @ form(r['cands'][i]['sql'])), -i))
        return max(live, key=lambda i: (tot_(i), -i))
    return rep


base_v = np.array([r['cands'][naive(r)[1]]['ts'] for r in R], int)
print(f'\n=== 变体对比(朴素基线 {100*base_v.mean():.2f})===')
res = {}
for mode, lab in [('col', '列名 medoid'), ('row', '行集 medoid'), ('val', '值集 medoid'),
                  ('all', '三者平均 medoid'), ('form', '设计A 形式规则'),
                  ('col+form', '列名 medoid → 形式规则打破平局')]:
    rep = make(mode)
    v = np.array([r['cands'][rep(r)]['ts'] for r in R], int)
    w = int(((v == 1) & (base_v == 0)).sum()); l = int(((base_v == 1) & (v == 0)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    res[mode] = v
    print(f'  {lab:28s} QM-TS {100*v.mean():.2f}  (Δ {100*(v.mean()-base_v.mean()):+.2f})  '
          f'赢{w:3d}/输{l:3d}  χ²={chi:.2f}{" SIG" if chi > 3.84 else ""}')

# ---- bootstrap over dialogues ----
dl = sorted({r['dialog_id'] for r in R})
idx = defaultdict(list)
for i, r in enumerate(R): idx[r['dialog_id']].append(i)
print(f'\n=== 按对话自助重采样 2000 次的 Δ 分布(vs 朴素)===')
rng = random.Random(0)
for mode, lab in [('col', '列名 medoid'), ('all', '三者平均 medoid'), ('col+form', '列名+形式')]:
    v = res[mode]; ds = []
    for _ in range(2000):
        pick = [idx[rng.choice(dl)] for _ in dl]
        ii = [j for p in pick for j in p]
        ds.append(100 * (v[ii].mean() - base_v[ii].mean()))
    ds = np.array(ds)
    print(f'  {lab:24s} 均值 {ds.mean():+.2f}  95%CI [{np.percentile(ds,2.5):+.2f}, '
          f'{np.percentile(ds,97.5):+.2f}]  P(Δ>0)={100*(ds>0).mean():.1f}%')
