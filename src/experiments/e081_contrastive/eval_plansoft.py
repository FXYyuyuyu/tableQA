#!/usr/bin/env python3
"""e088/e089 evaluation: does making the plan a SOFT PRIOR (context only, no answer shape) recover
the depth collapse that e086 could not?

Reports, for e085 (6 slots) / e086 (6 slots + TABLES fixes) / e088 (3 slots) / e089 (5 slots):
  1. TS by turn depth, against e055 (end-to-end, the pool's strongest member)
  2. McNemar vs e086 (the direct predecessor) at turn3+ and overall
  3. error agreement with the 8-candidate pool and the residual on the decorrelation-accuracy
     frontier TS = 0.68 * agreement + 25.9
  4. pool value: addition and every equal-size replacement, under the deployed rule
  5. mechanism diagnostics: projection match with gold, SQL/plan table count vs gold, by depth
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
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2: sql = s2
    return sql


ADD = {'e085': 'e085_planedit', 'e086': 'e086_planedit2',
       'e088': 'e088_plansoft3', 'e089': 'e089_plansoft5'}
ADD = {k: v for k, v in ADD.items() if os.path.exists(f'src/runs/{v}/traces.jsonl')}
LOADED = {}
for tag, run in ADD.items():
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    LOADED[tag] = d
    print(f'  载入 {tag:5s} {len(d)} 轮', flush=True)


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
args = [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold']) for r in R]
with ProcessPoolExecutor(max_workers=20) as ex:
    outs = list(ex.map(work, args, chunksize=8))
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
IDX['e055'] = 0
B8 = list(range(8)); SH = ['e055', 'e054', 'e056', 'e057', 'e005', 'e007', 'e020', 'NL']
TAGS = list(ADD)
DEPTH = np.array([min(r['turn_id'], 3) for r in R])
DN = ['turn0', 'turn1', 'turn2', 'turn3+']


def ts_of(i): return np.array([r['cands'][i]['ts'] for r in R], int)


print('\n=== 1. 逐轮深 TS(单候选,gold-free 修复后)===')
cols = ['e055'] + TAGS
V = {c: ts_of(IDX[c]) for c in cols}
print(f'  {"轮深":6s} {"n":>4s} ' + ' '.join(f'{c:>8s}' for c in cols))
for d in range(4):
    m = DEPTH == d
    print(f'  {DN[d]:6s} {m.sum():4d} ' + ' '.join(f'{100*V[c][m].mean():8.2f}' for c in cols))
print(f'  {"全部":6s} {len(R):4d} ' + ' '.join(f'{100*V[c].mean():8.2f}' for c in cols))


def mcnemar(a, b, m=None):
    if m is None: m = np.ones(len(a), bool)
    w = int(((a == 1) & (b == 0) & m).sum()); l = int(((a == 0) & (b == 1) & m).sum())
    return w, l, (w - l) ** 2 / max(w + l, 1)


print('\n=== 2. McNemar(新臂 vs e086,以及 vs e055)===')
for t in TAGS:
    if t == 'e086': continue
    for ref in ('e086', 'e055'):
        if ref not in V: continue
        for lab, m in (('turn3+', DEPTH == 3), ('全部', np.ones(len(R), bool))):
            w, l, chi = mcnemar(V[t], V[ref], m)
            print(f'  {t} vs {ref:5s} {lab:6s} 赢{w:3d}/输{l:3d} χ²={chi:5.2f}'
                  f'{" SIG" if chi > 3.84 else ""}')


def err_agree(a, b):
    both = same = 0
    for r in R:
        ca, cb = r['cands'][a], r['cands'][b]
        if ca['ts'] or cb['ts'] or not ca['sql'] or not cb['sql']: continue
        both += 1; same += (ca['sig'] is not None and ca['sig'] == cb['sig'])
    return same / max(both, 1)


print('\n=== 3. 错误一致率与前沿残差 ===')
print(f'  {"":6s} ' + ' '.join(f'{s:>6s}' for s in SH) + '    均值    TS  前沿预测  残差')
for t in TAGS:
    v = [100 * err_agree(IDX[t], j) for j in B8]
    mu = float(np.mean(v)); ts = 100 * V[t].mean(); pred = 0.68 * mu + 25.9
    print(f'  {t:6s} ' + ' '.join(f'{x:6.1f}' for x in v) +
          f'  {mu:6.1f} {ts:6.2f}   {pred:6.2f} {ts-pred:+6.2f}')

SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}
def colnames(sql, db):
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
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
def ev(pool):
    return (np.array([r['cands'][pick(r, pool)]['ts'] for r in R], int),
            100 * np.mean([any(r['cands'][i]['ts'] for i in pool) for r in R]))


base, base_or = ev(B8)
print(f'\n=== 4. 池内价值(基线 {100*base.mean():.2f} / oracle {base_or:.2f})===')
def rep(nm, pool):
    v, orc = ev(pool)
    w, l, chi = mcnemar(v, base)
    print(f'  {nm:26s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'oracle {orc:5.2f} 赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
for t in TAGS:
    if t in ('e085', 'e086'): continue
    E = IDX[t]
    rep(f'8 + {t}(扩容)', B8 + [E])
    for o, on in enumerate(SH):
        rep(f'{on} → {t}(替换)', [i for i in B8 if i != o] + [E])
    print()


print('=== 5. 机制诊断:投影与表数 ===')
def proj_of(s):
    m = re.search(r' select (.*?) from ', ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' ')
    return m.group(1) if m else ''
def plist(s):
    """Projection as an ORDERED list of bare column names. Order matters: the failure this arm
    targets is the plan copying the question's wording order (Continent,ContId) where gold and
    end-to-end generation both give schema order (ContId,Continent) - a set-level check would
    score that as a match and hide the whole mechanism."""
    return tuple(re.sub(r'^t\d+\.', '', x.strip()) for x in proj_of(s).split(',') if x.strip())
def tabs(s):
    s = re.sub(r'\s+', ' ', (s or '').lower())
    return {t for t in re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s)}
GT = {(str(r['dialog_id']), r['turn_id']): r['gold'] for r in R}
print(f'  {"":6s} {"轮深":6s} {"投影顺序一致%":>15s} {"投影集合一致%":>15s} '
      f'{"SQL表数-gold":>13s} {"plan表数-gold":>13s}')
for t in TAGS:
    for d in range(4):
        pm = []; ps = []; dt = []; dp = []
        for r in R:
            if min(r['turn_id'], 3) != d: continue
            k = (r['dialog_id'], r['turn_id']); rec = LOADED[t].get(k) or {}
            sq = rec.get('pred_sql', '') or ''; g = GT[k]
            if sq:
                a, b = plist(sq), plist(g)
                pm.append(a == b); ps.append(sorted(a) == sorted(b))
                dt.append(len(tabs(sq)) - len(tabs(g)))
            m = re.search(r'^TABLES:\s*(.*)$', rec.get('plan', '') or '', re.M)
            if m: dp.append(len([x for x in m.group(1).split(',') if x.strip()]) - len(tabs(g)))
        print(f'  {t:6s} {DN[d]:6s} {100*np.mean(pm) if pm else 0:15.1f} '
              f'{100*np.mean(ps) if ps else 0:15.1f} '
              f'{np.mean(dt) if dt else 0:+13.2f} {np.mean(dp) if dp else 0:+13.2f}')
