#!/usr/bin/env python3
"""e081 step 40c: evaluate the negative-example candidate (e082).

Adds e082 to the 21-candidate cache and answers the three questions that matter:
  1. standalone TS
  2. error correlation with the retrieval cluster - the whole point was to BREAK it
  3. value in the pool, as a REPLACEMENT (equal size) and as an addition
"""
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
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2: sql = s2
    return sql


NEW = {}
for l in open('src/runs/e082_negative/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); NEW[(str(t['dialog_id']), t['turn_id'])] = t


def work(args):
    k, db, gold = args
    raw = (NEW.get(k) or {}).get('pred_sql', '') or ''
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    ex = executor.run(sql or '', db)
    return {'name': 'e082_negative', 'raw': raw, 'sql': sql,
            'repaired': bool(raw) and sql != raw,
            'ts': bool(ex_correct(sql, gold, db)) if sql else False,
            'status': ex.status, 'n_rows': ex.n_rows, 'n_cols': len(ex.columns)}


R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache21.jsonl', encoding='utf-8')]
args = [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold']) for r in R]
with ProcessPoolExecutor(max_workers=20) as ex:
    outs = list(ex.map(work, args, chunksize=8))
# recompute per-turn signature ids over the 22 candidates
for r, o in zip(R, outs):
    sigs = {}
    cs = r['cands'] + [o]
    for c in cs:
        c['sig'] = None
        if c['status'] == 'ok' and c['n_rows'] > 0:
            e = executor.run(c['sql'] or '', r['db_id'])
            c['sig'] = sigs.setdefault((tuple(sorted(e.rows)), len(e.columns)), len(sigs))
    r['cands'] = cs
NAMES = [c['name'] for c in R[0]['cands']]
IDX = {n: i for i, n in enumerate(NAMES)}
E = IDX['e082_negative']; N = len(R); BASE8 = list(range(8)); RC = [0, 1, 2, 3]
print(f'=== e082 负例提示候选 ===')
print(f'  单候选 QM-TS(执行口径): {100*np.mean([r["cands"][E]["ts"] for r in R]):.2f}   '
      f'(对照 e055 {100*np.mean([r["cands"][0]["ts"] for r in R]):.2f})')
print(f'  有负例块的轮次占比: '
      f'{100*np.mean([bool((NEW.get((r["dialog_id"], r["turn_id"])) or {}).get("neg_block")) for r in R]):.1f}%')


def err_agree(a, b):
    both = same = 0
    for r in R:
        ca, cb = r['cands'][a], r['cands'][b]
        if ca['ts'] or cb['ts'] or not ca['sql'] or not cb['sql']: continue
        both += 1; same += (ca['sig'] is not None and ca['sig'] == cb['sig'])
    return same/max(both, 1)


intra = np.mean([err_agree(a, b) for a, b in itertools.combinations(RC, 2)])
print(f'\n=== 错误相关性(这是负例提示要打破的东西)===')
print(f'  检索簇内部两两基准          {100*intra:.1f}%')
print(f'  e082 与检索簇平均          {100*np.mean([err_agree(E, j) for j in RC]):.1f}%')
print(f'  e082 与 e055(同基座)      {100*err_agree(E, 0):.1f}%')
for nm in ['e005_full_qwen', 'e007_mult_qwen', 'NL_only', 'e063_bm25']:
    print(f'  对照 {nm:22s} {100*np.mean([err_agree(IDX[nm], j) for j in RC]):.1f}%')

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
base, base_or = ev(BASE8)
print(f'\n=== 池内价值(基线 8 候选 {100*base.mean():.2f} / oracle {base_or:.2f})===')
def rep(nm, pool):
    v, orc = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:32s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'oracle {orc:5.2f} 赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
rep('8 + e082(扩容)', BASE8 + [E])
for o in range(8):
    rep(f'{NAMES[o].split("_")[0]} → e082(替换)', [i for i in BASE8 if i != o] + [E])
