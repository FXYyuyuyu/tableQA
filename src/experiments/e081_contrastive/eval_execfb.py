#!/usr/bin/env python3
"""e083 evaluation: does execution-grounded regeneration work?

Three separate questions, in order of importance:
  1. DOES THE FEEDBACK ITSELF WORK? draft (stage 1) vs final (stage 2), independent of any pool -
     how often does it rewrite, and of the rewrites how many fix vs break. This is the mechanism test.
  2. DOES IT DECORRELATE? error agreement against every existing pool member (the design constraint
     from step 41: a useful new candidate must average below ~50% against ALL members, not just the
     retrieval cluster, while keeping standalone TS >= ~62).
  3. IS IT WORTH A POOL SLOT? as an addition and as an equal-size replacement.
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
for l in open('src/runs/e083_execfeedback/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); NEW[(str(t['dialog_id']), t['turn_id'])] = t


def work(args):
    k, db, gold = args
    t = NEW.get(k) or {}
    out = {}
    for tag, key in (('final', 'pred_sql'), ('draft', 'draft_sql')):
        raw = t.get(key, '') or ''
        try: sql = repair(raw, db) if raw else ''
        except Exception: sql = raw
        ex = executor.run(sql or '', db)
        out[tag] = {'sql': sql, 'status': ex.status, 'n_rows': ex.n_rows,
                    'ts': bool(ex_correct(sql, gold, db)) if sql else False}
    out['changed'] = bool(t.get('changed'))
    return out


R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
args = [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold']) for r in R]
with ProcessPoolExecutor(max_workers=20) as ex:
    outs = list(ex.map(work, args, chunksize=8))

# ---------- 1. mechanism test: draft vs final ----------
n = len(R)
d_ok = sum(o['draft']['ts'] for o in outs); f_ok = sum(o['final']['ts'] for o in outs)
ch = [o for o in outs if o['changed']]
fix = sum(1 for o in ch if o['final']['ts'] and not o['draft']['ts'])
brk = sum(1 for o in ch if o['draft']['ts'] and not o['final']['ts'])
neu = len(ch) - fix - brk
chi = (fix - brk) ** 2 / max(fix + brk, 1)
print('=== 1. 机制本身:执行反馈有没有用(与池子无关)===')
print(f'  草稿(阶段一)   QM-TS {100*d_ok/n:6.2f}   [对照 e055 = 66.67]')
print(f'  最终(阶段二)   QM-TS {100*f_ok/n:6.2f}   (Δ {100*(f_ok-d_ok)/n:+.2f})')
print(f'  改写率 {len(ch)}/{n} = {100*len(ch)/n:.1f}%')
print(f'  改写中: 修好 {fix} / 改坏 {brk} / 无变化 {neu}   净 {fix-brk:+d}  '
      f'McNemar χ²={chi:.2f}{" SIG" if chi > 3.84 else ""}')
print(f'  改写精度 {100*fix/max(fix+brk,1):.1f}%  (>50% 才有净收益)')
# where does it fire?
by_empty = Counter()
for o in outs:
    k = ('草稿空结果' if o['draft']['n_rows'] == 0 and o['draft']['status'] == 'ok'
         else '草稿执行失败' if o['draft']['status'] != 'ok' else '草稿正常返回')
    by_empty[(k, o['changed'])] += 1
print('\n  按草稿执行状态分层:')
for k in ['草稿正常返回', '草稿空结果', '草稿执行失败']:
    a = by_empty[(k, True)]; b = by_empty[(k, False)]
    if a + b: print(f'    {k:12s} 改写 {a:4d}/{a+b:4d} = {100*a/(a+b):5.1f}%')

# ---------- 2. decorrelation ----------
for r, o in zip(R, outs):
    cs = r['cands'] + [dict(name='e083_execfb', **o['final'])]
    sigs = {}
    for c in cs:
        c['sig'] = None
        if c['status'] == 'ok' and c['n_rows'] > 0:
            e = executor.run(c['sql'] or '', r['db_id'])
            c['sig'] = sigs.setdefault((tuple(sorted(e.rows)), len(e.columns)), len(sigs))
    r['cands'] = cs
NAMES = [c['name'] for c in R[0]['cands']]
IDX = {n_: i for i, n_ in enumerate(NAMES)}
E = IDX['e083_execfb']; B8 = list(range(8))


def err_agree(a, b):
    both = same = 0
    for r in R:
        ca, cb = r['cands'][a], r['cands'][b]
        if ca['ts'] or cb['ts'] or not ca['sql'] or not cb['sql']: continue
        both += 1; same += (ca['sig'] is not None and ca['sig'] == cb['sig'])
    return same/max(both, 1)


SH = ['e055', 'e054', 'e056', 'e057', 'e005', 'e007', 'e020', 'NL']
vals = [100*err_agree(E, j) for j in B8]
print('\n=== 2. 解相关(设计约束:对全池平均 < ~50% 且 TS >= ~62)===')
print(f'  {"":16s} ' + ' '.join(f'{s:>6s}' for s in SH) + '   最小  平均')
print(f'  {"e083_execfb":16s} ' + ' '.join(f'{v:6.1f}' for v in vals) +
      f'  {min(vals):5.1f} {np.mean(vals):5.1f}')
print(f'  【对照】池内成员自身平均区间 52.2–57.1;e067 40.8(但 TS 51.45);e053 53.9;e082 56.1')
print(f'  e083 单候选 TS {100*f_ok/n:.2f}')

# ---------- 3. pool value ----------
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
print(f'\n=== 3. 池内价值(基线 {100*base.mean():.2f} / oracle {base_or:.2f})===')
def rep(nm, pool):
    v, orc = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi_ = (w-l)**2/max(w+l, 1)
    print(f'  {nm:30s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'oracle {orc:5.2f} 赢{w:3d}/输{l:3d} χ²={chi_:5.2f}{" SIG" if chi_ > 3.84 else ""}')
rep('8 + e083(扩容)', B8 + [E])
for o, on in enumerate(SH):
    rep(f'{on} → e083(替换)', [i for i in B8 if i != o] + [E])

# ---------- 4. gated acceptance: only take the rewrite when the signal is UNAMBIGUOUS ----------
print('\n=== 4. 门控接受:只在执行信号无歧义时采纳改写 ===')
raw = {}
for l in open('src/runs/e083_execfeedback/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); raw[(str(t['dialog_id']), t['turn_id'])] = t
gates = {
    '全部采纳(=当前 e083)': lambda o, t: True,
    '仅草稿空结果时采纳':      lambda o, t: o['draft']['n_rows'] == 0 and o['draft']['status'] == 'ok',
    '仅草稿执行失败时采纳':     lambda o, t: o['draft']['status'] != 'ok',
    '空结果或执行失败时采纳':    lambda o, t: o['draft']['n_rows'] == 0 or o['draft']['status'] != 'ok',
    '仅草稿正常返回时采纳':     lambda o, t: o['draft']['status'] == 'ok' and o['draft']['n_rows'] > 0,
    '改写后非空才采纳':       lambda o, t: o['final']['status'] == 'ok' and o['final']['n_rows'] > 0,
    '空/失败 且 改写后非空':    lambda o, t: (o['draft']['n_rows'] == 0 or o['draft']['status'] != 'ok')
                                          and o['final']['status'] == 'ok' and o['final']['n_rows'] > 0,
}
d_ok_arr = np.array([o['draft']['ts'] for o in outs], int)
print(f'  {"门控":26s} {"采纳":>5s} {"QM-TS":>7s} {"Δvs草稿":>8s} {"修好":>4s} {"改坏":>4s} {"精度":>6s}')
for nm, g in gates.items():
    v = d_ok_arr.copy(); acc = fx = bk = 0
    for i, (r, o) in enumerate(zip(R, outs)):
        if not o['changed']: continue
        t = raw.get((r['dialog_id'], r['turn_id']), {})
        if not g(o, t): continue
        acc += 1; v[i] = o['final']['ts']
        fx += (o['final']['ts'] and not o['draft']['ts'])
        bk += (o['draft']['ts'] and not o['final']['ts'])
    print(f'  {nm:26s} {acc:5d} {100*v.mean():7.2f} {100*(v.mean()-d_ok_arr.mean()):+8.2f} '
          f'{fx:4d} {bk:4d} {100*fx/max(fx+bk,1):5.1f}%')
