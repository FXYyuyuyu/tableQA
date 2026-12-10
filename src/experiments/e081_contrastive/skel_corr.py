#!/usr/bin/env python3
"""e081 step 41: does SKELETON-FIRST reasoning decorrelate errors?

The user proposes a skeleton-first pipeline (structure -> verify -> fill). Its single-call form was
already run (e053: think + skeleton-first prompt, 61.76 TS; e053b balanced variant; e067 no-think
skeleton). Measuring their error correlation with the retrieval cluster tells us whether changing the
GENERATION ORDER decorrelates at all - which is the premise of the whole proposal.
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


NEWRUNS = ['e053_skeleton', 'e053b_skelbal', 'e067_nothink_skel', 'e082_negative']
LOADED = {}
for rn in NEWRUNS:
    d = {}
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    LOADED[rn] = d


def work(args):
    k, db, gold = args
    out = []
    for rn in NEWRUNS:
        raw = (LOADED[rn].get(k) or {}).get('pred_sql', '') or ''
        try: sql = repair(raw, db) if raw else ''
        except Exception: sql = raw
        ex = executor.run(sql or '', db)
        out.append({'name': rn, 'sql': sql, 'status': ex.status, 'n_rows': ex.n_rows,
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
RC = [0, 1, 2, 3]


def err_agree(a, b):
    both = same = 0
    for r in R:
        ca, cb = r['cands'][a], r['cands'][b]
        if ca['ts'] or cb['ts'] or not ca['sql'] or not cb['sql']: continue
        both += 1; same += (ca['sig'] is not None and ca['sig'] == cb['sig'])
    return same/max(both, 1)


intra = np.mean([err_agree(a, b) for a, b in itertools.combinations(RC, 2)])
print('=== 改变"生成顺序"能否解错误相关?(与检索簇的错误一致率)===')
print(f'  {"候选":26s} {"单候选TS":>8s} {"错误一致率":>10s}  说明')
print(f'  {"[检索簇内部两两]":26s} {"":>8s} {100*intra:9.1f}%  ← 基准')
rows = [('e053_skeleton', 'think + 骨架优先(单次调用)'),
        ('e053b_skelbal', 'think + 骨架优先(平衡变体)'),
        ('e067_nothink_skel', 'no-think + 骨架优先'),
        ('e082_negative', 'think + 负例提示'),
        ('e005_full_qwen', '【对照】no-think 结构化'),
        ('e007_mult_qwen', '【对照】no-think 多重性'),
        ('NL_only', '【对照】仅问句历史')]
for nm, desc in rows:
    i = IDX[nm]
    ts = 100*np.mean([r['cands'][i]['ts'] for r in R])
    ea = 100*np.mean([err_agree(i, j) for j in RC])
    mark = ' ★解相关' if ea < 100*intra - 5 else ''
    print(f'  {nm:26s} {ts:8.2f} {ea:9.1f}%  {desc}{mark}')
print(f'\n  骨架优先 vs no-think 的关键对比:')
print(f'    e053(think+骨架) 错误一致率 {100*np.mean([err_agree(IDX["e053_skeleton"], j) for j in RC]):.1f}%'
      f'  vs  e005(no-think) {100*np.mean([err_agree(IDX["e005_full_qwen"], j) for j in RC]):.1f}%')
print(f'    e067(no-think+骨架) {100*np.mean([err_agree(IDX["e067_nothink_skel"], j) for j in RC]):.1f}%'
      f'  ← 同时改推理模式与生成顺序')

# ---------- pool value of the skeleton-first candidates ----------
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
B8 = list(range(8))
base, base_or = ev(B8)
print(f'\n=== 池内价值(基线 {100*base.mean():.2f} / oracle {base_or:.2f})===')
def rep(nm, pool):
    v, orc = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:34s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'oracle {orc:5.2f} 赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
for nm in ['e053_skeleton', 'e067_nothink_skel', 'e053b_skelbal']:
    rep(f'8 + {nm}(扩容)', B8 + [IDX[nm]])
for o, on in [(1, 'e054'), (2, 'e056'), (6, 'e020'), (3, 'e057')]:
    rep(f'{on} → e053_skeleton(替换)', [i for i in B8 if i != o] + [IDX['e053_skeleton']])
rep('8 + e053 + e067(双骨架)', B8 + [IDX['e053_skeleton'], IDX['e067_nothink_skel']])
rep('e056→e053 且 e054→e067', [i for i in B8 if i not in (1, 2)] +
    [IDX['e053_skeleton'], IDX['e067_nothink_skel']])
print('\n=== 解相关 vs 准确率的权衡 ===')
pts = [('e067_nothink_skel', 40.5, 51.45), ('e005_full_qwen', 49.1, 62.18),
       ('e007_mult_qwen', 51.0, 60.93), ('NL_only', 53.4, 64.42),
       ('e053_skeleton', 55.6, 62.18), ('e053b_skelbal', 58.0, 61.10),
       ('e082_negative', 60.8, 65.42)]
x = np.array([p[1] for p in pts]); y = np.array([p[2] for p in pts])
print(f'  错误一致率 与 单候选TS 的相关系数 r = {np.corrcoef(x, y)[0,1]:+.3f}')
print('  ⇒ 解相关越强,单候选越弱 —— 这是这条路线的结构性代价')

# ---------- is the new candidate decorrelated from the pool's EXISTING decorrelated members? ----------
print('\n=== 错误一致率矩阵:新候选 vs 池内各成员(不只是检索簇)===')
POOLM = [('e055', 0), ('e054', 1), ('e056', 2), ('e057', 3),
         ('e005', 4), ('e007', 5), ('e020', 6), ('NL', 7)]
NEWC = ['e053_skeleton', 'e067_nothink_skel', 'e082_negative']
print(f'  {"新候选":20s} ' + ' '.join(f'{n:>6s}' for n, _ in POOLM) + '   最小  平均')
for nm in NEWC:
    i = IDX[nm]
    vals = [100*err_agree(i, j) for _, j in POOLM]
    print(f'  {nm:20s} ' + ' '.join(f'{v:6.1f}' for v in vals) +
          f'  {min(vals):5.1f} {np.mean(vals):5.1f}')
print(f'\n  【对照】池内成员彼此:')
for n, i in POOLM:
    vals = [100*err_agree(i, j) for m, j in POOLM if j != i]
    print(f'  {n:20s} ' + ' '.join(f'{100*err_agree(i,j):6.1f}' if j != i else f'{"—":>6s}'
                                   for _, j in POOLM) + f'  {min(vals):5.1f} {np.mean(vals):5.1f}')
