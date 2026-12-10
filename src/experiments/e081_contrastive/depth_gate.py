#!/usr/bin/env python3
"""e088 follow-up: e088 matches end-to-end overall but is far stronger than the pool's deep-turn
behaviour, so the obvious question is whether it is worth a slot ONLY where it wins.

Tests (a) the deployed rule's realized TS by depth, (b) e088 added to the pool at turn>=k only,
(c) e088 taken outright at turn>=k, for every k. Permutation null over the depth threshold, because
picking the best k out of 4 on the same dev set is exactly the kind of search that manufactures
a +0.3 that does not exist.
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}
def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data','sparc','database',db,db+'.sqlite'))
    if s2: sql = s2
    return sql
ADD = {'e088': 'e088_plansoft3', 'e089': 'e089_plansoft5', 'e086': 'e086_planedit2'}
LOADED = {}
for tag, run in ADD.items():
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    LOADED[tag] = d
def work(args):
    k, db, gold = args
    out = []
    for tag in ADD:
        raw = (LOADED[tag].get(k) or {}).get('pred_sql', '') or ''
        try: sql = repair(raw, db) if raw else ''
        except Exception: sql = raw
        ex = executor.run(sql or '', db)
        out.append({'name': tag, 'sql': sql, 'status': ex.status, 'n_rows': ex.n_rows,
                    'ts': bool(ex_correct(sql, gold, db)) if sql else False})
    return out
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
with ProcessPoolExecutor(max_workers=20) as ex:
    outs = list(ex.map(work, [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold']) for r in R],
                       chunksize=8))
for r, o in zip(R, outs):
    cs = r['cands'] + o
    sigs = {}
    for c in cs:
        c['sig'] = None
        if c['status'] == 'ok' and c['n_rows'] > 0:
            e = executor.run(c['sql'] or '', r['db_id'])
            c['sig'] = sigs.setdefault((tuple(sorted(e.rows)), len(e.columns)), len(sigs))
    r['cands'] = cs
IDX = {c['name']: i for i, c in enumerate(R[0]['cands'])}
B8 = list(range(8)); D = np.array([r['turn_id'] for r in R])
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}
def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db); _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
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
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
base = np.array([r['cands'][pick(r, B8)]['ts'] for r in R], int)
E = IDX['e088']
print(f'=== 部署规则 vs e088 单候选,按轮深 ===')
print(f'  {"轮深":6s} {"n":>4s} {"部署规则":>9s} {"e088":>8s} {"池oracle":>9s}')
for d, lab in ((0,'turn0'),(1,'turn1'),(2,'turn2'),(3,'turn3+')):
    m = (D == d) if d < 3 else (D >= 3)
    orc = 100*np.mean([any(r['cands'][i]['ts'] for i in B8) for r, k in zip(R, m) if k])
    print(f'  {lab:6s} {m.sum():4d} {100*base[m].mean():9.2f} '
          f'{100*np.mean([r["cands"][E]["ts"] for r, k in zip(R, m) if k]):8.2f} {orc:9.2f}')
print(f'  {"全部":6s} {len(R):4d} {100*base.mean():9.2f} '
      f'{100*np.mean([r["cands"][E]["ts"] for r in R]):8.2f}')
def mc(a, b):
    w = int(((a==1)&(b==0)).sum()); l = int(((a==0)&(b==1)).sum())
    return w, l, (w-l)**2/max(w+l,1)
print(f'\n=== 深轮门控(基线 {100*base.mean():.2f})===')
for tag in ('e088', 'e089', 'e086'):
    E = IDX[tag]
    for k in (1, 2, 3, 4):
        gate = D >= k
        add = np.array([r['cands'][pick(r, B8+[E])]['ts'] if g else b
                        for r, g, b in zip(R, gate, base)], int)
        out = np.array([r['cands'][E]['ts'] if g else b for r, g, b in zip(R, gate, base)], int)
        wa, la, ca = mc(add, base); wo, lo, co = mc(out, base)
        print(f'  {tag} turn>={k} ({gate.sum():4d}轮)  入池 {100*add.mean():6.2f} (Δ{100*(add.mean()-base.mean()):+5.2f}) '
              f'赢{wa:3d}/输{la:3d} χ²={ca:5.2f}{" SIG" if ca>3.84 else ""}   '
              f'直取 {100*out.mean():6.2f} (Δ{100*(out.mean()-base.mean()):+5.2f}) '
              f'赢{wo:3d}/输{lo:3d} χ²={co:5.2f}{" SIG" if co>3.84 else ""}')
