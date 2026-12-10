#!/usr/bin/env python3
"""完整组合:train 证伪剪枝 + P4 空簇回退 + e097 历史链一致路由(否定轮 + 下游轮同步)。

三个机制作用面互不重叠:
  剪枝  所有 ≥2 簇的轮次(生效 51 轮)          —— 选择端
  回退  胜出簇执行结果为空的轮次(63 轮)         —— 选择端
  路由  否定轮 46 + 其下游轮 24 = 70 轮        —— 生成端(检索提示词)
路由按"顶替 e055 槽位"实现,e055 是主候选;其余 7 个候选不变。
⚠️ e097 为 DashScope API 生成,池内 8 候选为本地 vLLM;来源差实测 −0.44pp。
"""
import json, os, re, sys, sqlite3, hashlib
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
import networkx as nx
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
N = len(R); SQ0 = [[c['sql'] for c in r['cands']] for r in R]
TS0 = np.array([[c['ts'] for c in r['cands']] for r in R], int)
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
ISNEG = np.array([bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' '))
                  for r in R])
KEY = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
E97 = {}
for l in open('src/runs/e097_routed/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); E97[KEY[(str(t['dialog_id']), t['turn_id'])]] = t
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
with ProcessPoolExecutor(max_workers=20) as ex:
    o97 = dict(zip(sorted(E97), ex.map(
        w, [(E97[q]['pred_sql'], R[q]['gold'], R[q]['db_id']) for q in sorted(E97)], chunksize=8)))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
_P = {}
def plan_rows(sql, db):
    k = (db, sql)
    if k not in _P:
        p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        try:
            con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
            _P[k] = [str(x[-1]).lower() for x in
                     con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()]
            con.close()
        except Exception: _P[k] = None
    return _P[k]
def K_p4(sql, db):
    rs = plan_rows(sql, db)
    seq = tuple(m.group(1) for x in (rs or [])
                for m in [re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)] if m)
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    if m:
        wc = m.group(1)
        wh = (len(re.findall(r'\band\b|\bor\b', wc)) + 1,
              tuple(sorted(set(re.findall(
                  r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', wc)))))
    else: wh = (0, ())
    return (seq, wh)
# train 规则
RULES = json.load(open(f'{OUT}/_train_rules.json'))
src = open(f'{OUT}/rule_search2.py').read().split('# ---------- train ----------')[0]
ns = {}; exec(src, ns)
cue_vec, prop_vec, CN, PROPN = ns['cue_vec'], ns['prop_vec'], list(ns['CUES']), ns['PROPN']
DC = np.array([cue_vec(r['question']) for r in R], bool)
def dprops(q, sql):
    e = exq(sql, R[q]['db_id'])
    return prop_vec(sql, R[q]['db_id'], e['n'] if e else 0, e['ncol'] if e else 0, e is not None)
def dcue(q, name):
    if name == '<any>': return True
    inv = name.endswith('(无)'); nm = name[:-3] if inv else name
    v = DC[q, CN.index(nm)]; return (not v) if inv else v
def hit(q, sql):
    pv = dprops(q, sql)
    def gp(name):
        inv = name.endswith('(无)'); nm = name[:-3] if inv else name
        v = pv[PROPN.index(nm)]; return (not v) if inv else v
    for p, n, cn, p1, p2 in RULES:
        if dcue(q, cn) and gp(p1) and (p2 is None or gp(p2)): return True
    return False
def stage2(cands, q):
    if len(cands) < 2: return cands[0]
    db = R[q]['db_id']
    cc = Counter(exq(s, db)['cols'] for s, _, _ in cands if exq(s, db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c[0], db) and exq(c[0], db)['cols'] == t] or cands
    return max(cands, key=lambda c: (float(SIGN @ form(c[0])), -c[1]))
def select(q, cands, prune, fb):
    db = R[q]['db_id']
    g = defaultdict(list)
    for j, (s, o, t) in enumerate(cands):
        e = exq(s, db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0]
    if prune and len(g) >= 2:
        H = {j: hit(q, cands[j][0]) for j in range(len(cands))}
        surv = [s for s in g if not all(H[j] for j in g[s])]
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (len(g[s]), -min(cands[j][1] for j in g[s]))); mem = g[s_]
    if fb and s_[0] == ():
        h = defaultdict(list)
        for j, (s, o, t) in enumerate(cands):
            e = exq(s, db)
            if e is not None: h[(e['sig'], K_p4(s, db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(cands[j][1] for j in h[s])))]
    return stage2([cands[j] for j in mem], q)
def build(q, route):
    c = [(SQ0[q][i], i, bool(TS0[q][i])) for i in range(8)]
    if route and q in E97 and o97[q][0]:
        if route == 'neg' and E97[q]['pass'] != 'A': return c
        c[0] = (o97[q][0], 0, bool(o97[q][1]))
    return c
def run(prune, fb, route):
    sq, ts = [], []
    for q in range(N):
        s, _, t = select(q, build(q, route), prune, fb)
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
CFG = [('A 现部署(收空版)', False, False, None),
       ('B + train 剪枝', True, False, None),
       ('C B + P4 空簇回退', True, True, None),
       ('D B + e097 路由(仅否定轮)', True, False, 'neg'),
       ('E B + e097 路由(含下游同步)', True, False, 'all'),
       ('★F B + P4 回退 + e097 路由(全)', True, True, 'all')]
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
res = {}
for nm, pr, fb, rt in CFG:
    sqls, v = run(pr, fb, rt); res[nm] = (official(sqls, nm.split()[0].replace('★', '')), v)
print('=== 官方六指标 ===')
print(f'  {"配置":32s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, (m, v) in res.items():
    print(f'  {nm:32s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
ma = res['A 现部署(收空版)'][0]
print(f'\n  {"相对 A":32s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, (m, v) in res.items():
    if nm.startswith('A '): continue
    print(f'  {nm:32s} ' + ' '.join(f'{m[c]-ma[c]:+7.2f}' for c in cols))
va = res['A 现部署(收空版)'][1]
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
print(f'\n  {"配置":32s} {"赢/输":>9s} {"95%CI(QM-TS)":>18s} {"P(Δ>0)":>7s}')
for nm, (m, v) in res.items():
    if nm.startswith('A '): continue
    ww = int(((v == 1) & (va == 0)).sum()); ll = int(((v == 0) & (va == 1)).sum())
    d = v - va; byd = defaultdict(list)
    for q in range(N): byd[DID[q]].append(d[q])
    o = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100*sum(sum(byd[x]) for x in smp)/max(sum(len(byd[x]) for x in smp), 1))
    o = np.array(o)
    print(f'  {nm:32s} {ww:4d}/{ll:<4d} '
          f'[{np.percentile(o,2.5):+6.2f},{np.percentile(o,97.5):+6.2f}] {100*(o>0).mean():6.1f}%')
