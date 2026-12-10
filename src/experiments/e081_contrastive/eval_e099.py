#!/usr/bin/env python3
"""e099 结构显式引导:候选级同源对照 + 结构命中率 + 过度应用监控 + 池级/叠加。"""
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
QI = {KEY[q]: q for q in range(N)}
SQ0 = [[c['sql'] for c in r['cands']] for r in R]
TS0 = np.array([[c['ts'] for c in r['cands']] for r in R], int)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
SLOT = {'e055': 0, 'e054': 1, 'e057': 3}
RUNS = {'e055': 'e099_struct', 'e054': 'e099_struct_e054', 'e057': 'e099_struct_e057'}
APIR = {'e055': 'e091_api_e055', 'e054': 'e091_api_e054', 'e057': 'e091_api_e057'}
def load(run, key='pred_sql'):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t.get(key, '')
    return d
L99 = {k: load(v) for k, v in RUNS.items()}
LOP = {k: load(v, 'structure') for k, v in RUNS.items()}
LAPI = {k: load(v) for k, v in APIR.items()}
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
jobs, meta = [], []
for src, LL in (('s', L99), ('a', LAPI)):
    for k in RUNS:
        for q in range(N):
            jobs.append((LL[k].get(KEY[q], '') or '', R[q]['gold'], R[q]['db_id'])); meta.append((src, k))
with ProcessPoolExecutor(max_workers=20) as ex:
    o = list(ex.map(w, jobs, chunksize=32))
D = {}; i = 0
for src in ('s', 'a'):
    for k in RUNS: D[(src, k)] = o[i:i+N]; i += N
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
ST = {'EXCEPT/NOT IN': lambda s: 'except' in s or ' not in ' in s,
      'INTERSECT': lambda s: 'intersect' in s, 'UNION': lambda s: ' union ' in s,
      'DISTINCT': lambda s: ' distinct ' in s,
      'GROUP BY': lambda s: bool(re.search(r'\bgroup by\b', s)),
      'ORDER BY+LIMIT': lambda s: bool(re.search(r'\border by\b', s)) and ' limit ' in s,
      '嵌套子查询': lambda s: s.count('select') > 1}
print('=== 候选级同源对照(同为 API,唯一差别是结构引导)===')
print(f'  {"配置":8s} {"API原版":>8s} {"e099":>8s} {"Δ":>7s} {"赢/输":>9s} {"有SET_OP行":>10s}')
for k in RUNS:
    a = np.array([x[1] for x in D[('a', k)]], int); b = np.array([x[1] for x in D[('s', k)]], int)
    ww = int(((b == 1) & (a == 0)).sum()); ll = int(((b == 0) & (a == 1)).sum())
    nop = sum(1 for q in range(N) if (LOP[k].get(KEY[q]) or '').strip())
    print(f'  {k:8s} {100*a.mean():8.2f} {100*b.mean():8.2f} {100*(b.mean()-a.mean()):+7.2f} '
          f'{ww:4d}/{ll:<4d} {100*nop/N:9.1f}%')
print('\n=== 结构命中率(gold 用某结构时预测也用)/ 过度应用(gold 没用而预测用)===')
print(f'  {"结构":16s} {"gold":>6s} {"命中API":>8s} {"命中e099":>9s} {"Δ":>7s} '
      f'{"误用API":>8s} {"误用e099":>9s} {"Δ":>7s}')
for nm, f in ST.items():
    g = np.array([f(norm(R[q]['gold'])) for q in range(N)])
    if g.sum() < 10: continue
    ha = np.mean([f(norm(D[('a', 'e055')][q][0])) for q in range(N) if g[q]])
    hs = np.mean([f(norm(D[('s', 'e055')][q][0])) for q in range(N) if g[q]])
    fa = np.mean([f(norm(D[('a', 'e055')][q][0])) for q in range(N) if not g[q]])
    fs = np.mean([f(norm(D[('s', 'e055')][q][0])) for q in range(N) if not g[q]])
    print(f'  {nm:16s} {int(g.sum()):6d} {100*ha:7.1f}% {100*hs:8.1f}% {100*(hs-ha):+7.1f} '
          f'{100*fa:7.2f}% {100*fs:8.2f}% {100*(fs-fa):+7.2f}')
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
RULES = json.load(open(f'{OUT}/_train_rules.json'))
ns2 = {}; exec(open(f'{OUT}/rule_search2.py').read().split('# ---------- train ----------')[0], ns2)
cue_vec, prop_vec, CN, PROPN = ns2['cue_vec'], ns2['prop_vec'], list(ns2['CUES']), ns2['PROPN']
DC = np.array([cue_vec(r['question']) for r in R], bool)
def hit(q, sql):
    e = exq(sql, R[q]['db_id'])
    pv = prop_vec(sql, R[q]['db_id'], e['n'] if e else 0, e['ncol'] if e else 0, e is not None)
    def gp(n_):
        inv = n_.endswith('(无)'); n2 = n_[:-3] if inv else n_
        v = pv[PROPN.index(n2)]; return (not v) if inv else v
    def gc(n_):
        if n_ == '<any>': return True
        inv = n_.endswith('(无)'); n2 = n_[:-3] if inv else n_
        v = DC[q, CN.index(n2)]; return (not v) if inv else v
    return any(gc(cn) and gp(p1) and (p2 is None or gp(p2)) for p, n_, cn, p1, p2 in RULES)
_P = {}
def K_p4(sql, db):
    kk = (db, sql)
    if kk not in _P:
        p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        try:
            con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
            rs = [str(x[-1]).lower() for x in con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()]
            con.close()
        except Exception: rs = []
        seq = tuple(m.group(1) for x in rs for m in
                    [re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)] if m)
        s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
        mm = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
        wh = ((len(re.findall(r'\band\b|\bor\b', mm.group(1))) + 1,
               tuple(sorted(set(re.findall(
                   r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', mm.group(1))))))
              if mm else (0, ()))
        _P[kk] = (seq, wh)
    return _P[kk]
def stage2(cands, q):
    if len(cands) < 2: return cands[0]
    db = R[q]['db_id']
    cc = Counter(exq(s, db)['cols'] for s, _, _ in cands if exq(s, db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c[0], db) and exq(c[0], db)['cols'] == t] or cands
    return max(cands, key=lambda c: (float(SIGN @ form(c[0])), -c[1]))
E97 = {}
for l in open('src/runs/e097_routed/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); E97[QI[(str(t['dialog_id']), t['turn_id'])]] = t
with ProcessPoolExecutor(max_workers=20) as ex:
    o97 = dict(zip(sorted(E97), ex.map(
        w, [(E97[q]['pred_sql'], R[q]['gold'], R[q]['db_id']) for q in sorted(E97)], chunksize=8)))
def pool(q, u99, u97):
    c = [(SQ0[q][i], i, bool(TS0[q][i])) for i in range(8)]
    if u99:
        for k, sl in SLOT.items():
            s, t = D[('s', k)][q]
            if s: c[sl] = (s, sl, bool(t))
    if u97 and q in E97 and o97[q][0]: c[0] = (o97[q][0], 0, bool(o97[q][1]))
    return c
def run(u99, u97, prune, fb):
    sq, ts = [], []
    for q in range(N):
        cands = pool(q, u99, u97); db = R[q]['db_id']
        g = defaultdict(list)
        for j, (s, ob, t) in enumerate(cands):
            e = exq(s, db)
            if e is not None: g[e['sig']].append(j)
        if not g: sq.append(cands[0][0]); ts.append(int(cands[0][2])); continue
        if prune and len(g) >= 2:
            H = {j: hit(q, cands[j][0]) for j in range(len(cands))}
            surv = [x for x in g if not all(H[j] for j in g[x])]
            if surv: g = {x: g[x] for x in surv}
        s_ = max(g, key=lambda x: (len(g[x]), -min(cands[j][1] for j in g[x]))); mem = g[s_]
        if fb and s_[0] == ():
            h = defaultdict(list)
            for j, (s, ob, t) in enumerate(cands):
                e = exq(s, db)
                if e is not None: h[(e['sig'], K_p4(s, db))].append(j)
            if h: mem = h[max(h, key=lambda x: (len(h[x]), -min(cands[j][1] for j in h[x])))]
        s, _, t = stage2([cands[j] for j in mem], q)
        sq.append(s); ts.append(int(t))
    return sq, np.array(ts, int)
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
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 池级 ===')
print(f'  {"配置":34s} ' + ' '.join(f'{c:>7s}' for c in cols))
V = {}
for nm, u99, u97, pr, fb in (('A 现部署(收空版)', 0, 0, 0, 0),
                             ('F 配置(剪枝+回退+e097路由)', 0, 1, 1, 1),
                             ('e099 换入 3 槽(无剪枝)', 1, 0, 0, 0),
                             ('e099 换入 3 槽 + 剪枝 + 回退', 1, 0, 1, 1),
                             ('★G F + e099 换入 3 槽', 1, 1, 1, 1)):
    sq, v = run(u99, u97, pr, fb); V[nm] = v
    m = official(sq, 'e99' + nm.split()[0].replace('★', ''))
    print(f'  {nm:34s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
va = V['A 现部署(收空版)']
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
print(f'\n  {"配置":34s} {"赢/输":>9s} {"95%CI(QM-TS)":>18s} {"P(Δ>0)":>7s}')
for nm, v in V.items():
    if nm.startswith('A '): continue
    ww = int(((v == 1) & (va == 0)).sum()); ll = int(((v == 0) & (va == 1)).sum())
    d = v - va; byd = defaultdict(list)
    for q in range(N): byd[DID[q]].append(d[q])
    o_ = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o_.append(100*sum(sum(byd[x]) for x in smp)/max(sum(len(byd[x]) for x in smp), 1))
    o_ = np.array(o_)
    print(f'  {nm:34s} {ww:4d}/{ll:<4d} '
          f'[{np.percentile(o_,2.5):+6.2f},{np.percentile(o_,97.5):+6.2f}] {100*(o_>0).mean():6.1f}%')
