#!/usr/bin/env python3
"""e081 step 44: every pool configuration involving the four API-generated candidates
(e082 negatives, e083 exec-feedback, e084 denotation, e085 plan-carry), so the question
"does e085 help if added or swapped in" is answered against combinations too, not just singles."""
import json, os, re, sys, itertools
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
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db]); sql = s1 or sql
    s2, _, _ = repair_value(sql, dbp); return s2 or sql


ADD = {'e082': 'e082_negative', 'e083': 'e083_execfeedback',
       'e084': 'e084_denotation', 'e085': 'e085_planedit'}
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
NAMES = [c['name'] for c in R[0]['cands']]
IDX = {n: i for i, n in enumerate(NAMES)}
B8 = list(range(8)); SH = ['e055', 'e054', 'e056', 'e057', 'e005', 'e007', 'e020', 'NL']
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
    return (np.array([r['cands'][pick(r, pool)]['ts'] for r in R], int),
            100*np.mean([any(r['cands'][i]['ts'] for i in pool) for r in R]))
base, base_or = ev(B8)
print(f'=== 基线 8 候选 {100*base.mean():.2f} / oracle {base_or:.2f} ===\n')
def rep(nm, pool):
    v, orc = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:34s} n={len(pool):2d} QM-TS {100*v.mean():6.2f} '
          f'(Δ{100*(v.mean()-base.mean()):+5.2f}) oracle {orc:5.2f} 赢{w:3d}/输{l:3d} '
          f'χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
E = {k: IDX[k] for k in ADD}
print('--- e085 单独 ---')
rep('8 + e085', B8 + [E['e085']])
for o, on in enumerate(SH):
    rep(f'{on} → e085', [i for i in B8 if i != o] + [E['e085']])
print('\n--- e085 与其他新候选组合 ---')
rep('8 + e085 + e083', B8 + [E['e085'], E['e083']])
rep('8 + e085 + e082', B8 + [E['e085'], E['e082']])
rep('8 + 全部四个新候选', B8 + list(E.values()))
rep('e020 → e085,e054 → e083', [i for i in B8 if i not in (1, 6)] + [E['e085'], E['e083']])
rep('e056 → e085,e020 → e083', [i for i in B8 if i not in (2, 6)] + [E['e085'], E['e083']])
