#!/usr/bin/env python3
"""e098 结构感知跨桶检索的候选级/池级效果 + 全局精细化分簇(P1–P4)与剪枝的交互。

用户第 2 问:当前平均簇数 1.86 太粗,把"空簇回退"用的执行计划拆细**全局启用**,
扩大簇间选择面。此前测过的全局拆细(∧AST / ∧形态 / ∧表集合)都是**无剪枝**条件下的,
与剪枝的交互没测过 —— 更细的簇给剪枝更高的分辨率,可能改变结论。
"""
import json, os, re, sys, sqlite3
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
from ast_v2 import ast2  # noqa
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    s1, _, _ = repair_join(sql, SCH[db], FS[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql
OUT = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); KEY = [(r['dialog_id'], r['turn_id']) for r in R]
SQ0 = [[c['sql'] for c in r['cands']] for r in R]
TS0 = np.array([[c['ts'] for c in r['cands']] for r in R], int)
NAMES = [c['name'] for c in R[0]['cands']]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
E98 = {'e055': 'e098_retr2', 'e054': 'e098_retr2_e054', 'e057': 'e098_retr2_e057'}
SLOT = {'e055': 0, 'e054': 1, 'e057': 3}
L = {}
for k, run in E98.items():
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    L[k] = d
# 同源基线:e091 API 原版
API = {}
for k, run in (('e055', 'e091_api_e055'), ('e054', 'e091_api_e054'), ('e057', 'e091_api_e057')):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    API[k] = d
def w(a):
    src, k, q = a
    raw = (L if src == 'v2' else API)[k].get(KEY[q], '')
    try: s = rep(raw, R[q]['db_id']) if raw else ''
    except Exception: s = raw
    return s, (bool(ex_correct(s, R[q]['gold'], R[q]['db_id'])) if s else False)
jobs = [(src, k, q) for src in ('v2', 'api') for k in E98 for q in range(N)]
with ProcessPoolExecutor(max_workers=20) as ex:
    o = list(ex.map(w, jobs, chunksize=32))
D = {}; i = 0
for src in ('v2', 'api'):
    for k in E98:
        D[(src, k)] = o[i:i+N]; i += N
print('=== e098 候选级效果(同源对照:同为 DashScope API,唯一差别是检索)===')
print(f'  {"配置":10s} {"API原版":>8s} {"e098 结构感知":>12s} {"Δ":>7s} {"赢/输":>9s} '
      f'{"触发216轮上Δ":>12s}')
TRIG = None
# 触发轮:与离线一致
src = open(f'{OUT}/retr_v2.py').read().split('ALL = [e for v')[0]
ns = {}; exec(src, ns)
from mtsql.planning.transition import TransitionIndex, classify_op
TI = TransitionIndex('sparc')
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
STRUCT = ns['STRUCT']
ALLEX = [e for v in TI.buckets.values() for e in v]
BFRAC = {op: {k: sum(1 for e in v if f(norm(e['cur_sql']))) / max(len(v), 1)
              for k, (f, _) in STRUCT.items()} for op, v in TI.buckets.items()}
def fired(q):
    ql = norm(R[q]['question']); op = classify_op(R[q]['question'])
    return any(c != 'agg' and re.search(pat, ql) and BFRAC.get(op, {}).get(c, 0.0) < 0.25
               for c, (f, pat) in STRUCT.items())
TRIG = np.array([fired(q) for q in range(N)])
for k in E98:
    a = np.array([x[1] for x in D[('api', k)]], int)
    b = np.array([x[1] for x in D[('v2', k)]], int)
    ww = int(((b == 1) & (a == 0)).sum()); ll = int(((b == 0) & (a == 1)).sum())
    print(f'  {k:10s} {100*a.mean():8.2f} {100*b.mean():12.2f} {100*(b.mean()-a.mean()):+7.2f} '
          f'{ww:4d}/{ll:<4d} {100*(b[TRIG].mean()-a[TRIG].mean()):+12.2f}')
print(f'  触发轮 {TRIG.sum()}({100*TRIG.mean():.1f}%)')
# ---------------- 池级 + 全局拆细 ----------------
_E = {}
def exq(sql, db):
    kk = (db, sql)
    if kk not in _E:
        e = executor.run(sql or '', db)
        _E[kk] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[kk]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
_P = {}
def plan_rows(sql, db):
    kk = (db, sql)
    if kk not in _P:
        p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        try:
            con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
            _P[kk] = [str(x[-1]).lower() for x in
                      con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()]; con.close()
        except Exception: _P[kk] = None
    return _P[kk]
def K_join(sql, db):
    rs = plan_rows(sql, db)
    return tuple(m.group(1) for x in (rs or [])
                 for m in [re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)] if m)
def K_where(sql, db):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    if not m: return (0, ())
    wc = m.group(1)
    return (len(re.findall(r'\band\b|\bor\b', wc)) + 1,
            tuple(sorted(set(re.findall(r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', wc)))))
KEYS = {'无拆细': None, 'P1 完整计划': lambda s, db: tuple(plan_rows(s, db) or []),
        'P2 JOIN序': K_join, 'P3 WHERE结构': K_where,
        'P4 JOIN序∧WHERE结构': lambda s, db: (K_join(s, db), K_where(s, db)),
        'AST': lambda s, db: ast2(s or '', db)}
RULES = json.load(open(f'{OUT}/_train_rules.json'))
src2 = open(f'{OUT}/rule_search2.py').read().split('# ---------- train ----------')[0]
ns2 = {}; exec(src2, ns2)
cue_vec, prop_vec, CN, PROPN = ns2['cue_vec'], ns2['prop_vec'], list(ns2['CUES']), ns2['PROPN']
DC = np.array([cue_vec(r['question']) for r in R], bool)
def hit(q, sql):
    e = exq(sql, R[q]['db_id'])
    pv = prop_vec(sql, R[q]['db_id'], e['n'] if e else 0, e['ncol'] if e else 0, e is not None)
    def gp(nm_):
        inv = nm_.endswith('(无)'); n2 = nm_[:-3] if inv else nm_
        v = pv[PROPN.index(n2)]; return (not v) if inv else v
    def gc(nm_):
        if nm_ == '<any>': return True
        inv = nm_.endswith('(无)'); n2 = nm_[:-3] if inv else nm_
        v = DC[q, CN.index(n2)]; return (not v) if inv else v
    return any(gc(cn) and gp(p1) and (p2 is None or gp(p2)) for p, n_, cn, p1, p2 in RULES)
def stage2(cands, q):
    if len(cands) < 2: return cands[0]
    db = R[q]['db_id']
    cc = Counter(exq(s, db)['cols'] for s, _, _ in cands if exq(s, db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c[0], db) and exq(c[0], db)['cols'] == t] or cands
    return max(cands, key=lambda c: (float(SIGN @ form(c[0])), -c[1]))
def run(cands_of, subkey, prune):
    sq, ts, nc = [], [], []
    for q in range(N):
        cands = cands_of(q); db = R[q]['db_id']
        g = defaultdict(list)
        for j, (s, o, t) in enumerate(cands):
            e = exq(s, db)
            if e is None: continue
            g[e['sig'] if subkey is None else (e['sig'], subkey(s, db))].append(j)
        nc.append(len(g))
        if not g: sq.append(cands[0][0]); ts.append(int(cands[0][2])); continue
        if prune and len(g) >= 2:
            H = {j: hit(q, cands[j][0]) for j in range(len(cands))}
            surv = [s_ for s_ in g if not all(H[j] for j in g[s_])]
            if surv: g = {s_: g[s_] for s_ in surv}
        mem = g[max(g, key=lambda s_: (len(g[s_]), -min(cands[j][1] for j in g[s_])))]
        s, _, t = stage2([cands[j] for j in mem], q)
        sq.append(s); ts.append(int(t))
    return sq, np.array(ts, int), np.mean(nc)
def pool_base(q): return [(SQ0[q][i], i, bool(TS0[q][i])) for i in range(8)]
def pool_v2(q):
    c = pool_base(q)
    for k, sl in SLOT.items():
        s, t = D[('v2', k)][q]
        if s: c[sl] = (s, sl, bool(t))
    return c
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(sqls, tag):
    by = defaultdict(dict)
    for r, s in zip(R, sqls): by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by)+1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100*qm; m[f'IM-{t.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    return m
print('\n=== 全局精细化分簇 × 剪枝(池 = 原 8 候选)===')
print(f'  {"拆细键":22s} {"剪枝":>4s} {"平均簇数":>7s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
_, b0, nc0 = run(pool_base, None, False)
for nm, kf in KEYS.items():
    for pr in (False, True):
        sq, v, nc = run(pool_base, kf, pr)
        ww = int(((v == 1) & (b0 == 0)).sum()); ll = int(((v == 0) & (b0 == 1)).sum())
        print(f'  {nm:22s} {"是" if pr else "否":>4s} {nc:7.2f} {100*v.mean():7.2f} '
              f'{100*(v.mean()-b0.mean()):+6.2f} {ww:4d}/{ll:<4d}')
print('\n=== e098 入池(替换 e055/e054/e057 三个槽位)===')
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print(f'  {"配置":30s} {"平均簇数":>7s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, pf, kf, pr in (('原 8 候选(无剪枝)', pool_base, None, False),
                       ('原 8 候选 + 剪枝', pool_base, None, True),
                       ('e098 换入 3 槽(无剪枝)', pool_v2, None, False),
                       ('e098 换入 3 槽 + 剪枝', pool_v2, None, True),
                       ('e098 + 剪枝 + P4 全局拆细', pool_v2, KEYS['P4 JOIN序∧WHERE结构'], True)):
    sq, v, nc = run(pf, kf, pr)
    m = official(sq, 'e98_' + nm[:6].replace(' ', ''))
    print(f'  {nm:30s} {nc:7.2f} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
