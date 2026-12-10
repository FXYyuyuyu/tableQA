#!/usr/bin/env python3
"""新部署栈 v3:
  (1) 不拆簇 + train 证伪剪枝(跨库、零 dev gold)+ 否定轮条件路由
  (2) 保留不拆簇投票;**仅当胜出簇执行结果为空/全体报错时**,启用 AST 拆细作为 fallback

否定路由三种集成方式都测(e096 是 API 生成而池内 8 候选是本地 vLLM,集成方式会影响结果):
  R1 直取:否定轮直接采用 e096 的 SQL
  R2 入池:否定轮把 e096 作为第 9 个候选加入投票
  R3 替换:否定轮用 e096 顶替主候选 e055 的槽位
"""
import json, os, re, sys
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
from ast_v2 import ast2  # noqa
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', SCH); _FSUP = {}
def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    if s2: sql = s2
    return sql
OUT = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); KEY = [(r['dialog_id'], r['turn_id']) for r in R]
SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
ISNEG = np.array([bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' '))
                  for r in R])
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
# e096
n96 = {}
for l in open('src/runs/e096_negretr/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); n96[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
def w96(a):
    k, db, gold = a
    raw = n96.get(k, '')
    try: s = repair(raw, db) if raw else ''
    except Exception: s = raw
    return (s, bool(ex_correct(s, gold, db)) if s else False)
with ProcessPoolExecutor(max_workers=20) as ex:
    o96 = list(ex.map(w96, [(k, r['db_id'], r['gold']) for k, r in zip(KEY, R)], chunksize=16))
S96 = [x[0] for x in o96]; T96 = np.array([x[1] for x in o96], int)
# ---------------- train 规则 ----------------
CUES = {'q_count': r'\b(how many|number of|count of|total number)\b',
        'q_list': r'\b(list|what are|which are|show me all|find all|names of|all the)\b',
        'q_super': r'\b(the most|the least|the largest|the smallest|the highest|the lowest|maximum|'
                   r'minimum|oldest|youngest|longest|shortest|top|best|worst)\b',
        'q_avg': r'\b(average|mean)\b', 'q_sum': r'\b(total|sum of)\b',
        'q_each': r'\b(each|per |for every|respectively|by each|group)\b',
        'q_both': r'\bboth\b', 'q_and': r'\band\b', 'q_or': r'\bor\b', 'q_not': NEG,
        'q_more': r'\b(more than|greater than|at least|over|above)\b',
        'q_less': r'\b(less than|fewer than|at most|under|below)\b',
        'q_order': r'\b(order|sort|rank|ascending|descending|alphabetical)\b',
        'q_distinct': r'\b(different|distinct|unique|various)\b',
        'q_single': r'\b(what is the|who is the|which one|name of the)\b',
        'q_between': r'\bbetween\b', 'q_when': r'\b(when|date|year|time)\b',
        'q_where_loc': r'\b(where|country|city|state|location)\b',
        'q_pron': r'\b(these|those|them|it|they|their|its)\b',
        'q_also': r'\b(also|as well|too)\b'}
_FK = {}
def fkg(db):
    if db not in _FK:
        g = nx.Graph()
        if db in SCH:
            for t in SCH[db]['tab_cols']: g.add_node(t)
            for (t1, c1), (t2, c2) in SCH[db]['fk']: g.add_edge(t1, t2)
        _FK[db] = g
    return _FK[db]
def cues_of(q):
    ql = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    return {k: bool(re.search(v, ql)) for k, v in CUES.items()}
def props_of(sql, db, n, ncol, ok):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    ts = {t for t in re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s) if t in fkg(db)}
    conn = True
    if len(ts) >= 2:
        try: conn = nx.is_connected(nx.Graph(fkg(db).subgraph(ts)))
        except Exception: conn = True
    return {'s_agg': bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
            's_count': 'count(' in s.replace(' ', ''), 's_avg': 'avg(' in s.replace(' ', ''),
            's_sum': 'sum(' in s.replace(' ', ''), 's_maxmin': bool(re.search(r'\b(max|min)\s*\(', s)),
            's_group': bool(re.search(r'\bgroup by\b', s)), 's_order': bool(re.search(r'\border by\b', s)),
            's_limit': bool(re.search(r'\blimit\b', s)), 's_desc': bool(re.search(r'\bdesc\b', s)),
            's_distinct': 'distinct' in s, 's_join': ' join ' in s, 's_join2': s.count(' join ') >= 2,
            's_nest': s.count('select') > 1, 's_star': bool(re.search(r'select\s+\*', s)),
            's_setop': any(k in s for k in ('union', 'intersect', 'except')),
            's_where': ' where ' in s, 's_neg': bool(re.search(r'(!=|<>|\bnot\b)', s)),
            's_like': ' like ' in s, 's_having': ' having ' in s,
            's_conn': conn, 's_multitab': len(ts) >= 2,
            'r_empty': ok and n == 0, 'r_one': ok and n == 1, 'r_many': ok and n > 1,
            'r_1col': ok and ncol == 1, 'r_manycol': ok and ncol >= 3}
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020',
         'e038c_train_e005', 'e031_e014_train']
rows = []
for rn in TRUNS:
    p = f'src/runs/{rn}/traces.jsonl'
    if os.path.exists(p):
        for l in open(p, encoding='utf-8'):
            if l.strip():
                t = json.loads(l)
                if t.get('pred_sql'): rows.append((t['db_id'], t['question'], t['pred_sql'], t['gold']))
def wex(a):
    db, q, p, g = a
    ep = executor.run(p, db); eg = executor.run(g, db)
    okp = ep.status == 'ok'; okg = eg.status == 'ok'
    return (not (okp and okg and sorted(ep.rows) == sorted(eg.rows)
                 and len(ep.columns) == len(eg.columns)),
            ep.n_rows if okp else 0, len(ep.columns) if okp else 0, okp)
with ProcessPoolExecutor(max_workers=20) as ex:
    tev = list(ex.map(wex, rows, chunksize=64))
TRC = [cues_of(q) for _, q, _, _ in rows]
TRP = [props_of(p, db, n, nc, ok) for (db, q, p, g), (w_, n, nc, ok) in zip(rows, tev)]
TRW = np.array([w_ for w_, _, _, _ in tev], int)
PKEYS = sorted(TRP[0])
RULES = []
for ck in list(CUES) + ['<any>']:
    for pk in PKEYS:
        for cpol in ((True, False) if ck != '<any>' else (True,)):
            for ppol in (True, False):
                idx = [j for j in range(len(TRW))
                       if (ck == '<any>' or TRC[j][ck] == cpol) and TRP[j][pk] == ppol]
                if len(idx) >= 80 and TRW[idx].mean() >= 0.65:
                    RULES.append((ck, cpol, pk, ppol))
print(f'train 挖出规则 {len(RULES)} 条(支持≥80,精度≥65%,跨 140 库)')
for ck, cpol, pk, ppol in RULES:
    idx = [j for j in range(len(TRW)) if (ck == '<any>' or TRC[j][ck] == cpol) and TRP[j][pk] == ppol]
    print(f'  {ck + ("" if cpol else "(无)"):14s} {pk + ("" if ppol else "(无)"):14s} '
          f'支持 {len(idx):5d} 精度 {100*TRW[idx].mean():5.1f}%')
DC = [cues_of(r['question']) for r in R]
def prop_i(q, sql):
    e = exq(sql, R[q]['db_id'])
    return props_of(sql, R[q]['db_id'], e['n'] if e else 0, e['ncol'] if e else 0, e is not None)
def hit(q, sql):
    p = prop_i(q, sql)
    return any((ck == '<any>' or DC[q][ck] == cpol) and p[pk] == ppol
               for ck, cpol, pk, ppol in RULES)
# ---------------- 选择 ----------------
def stage2(cands, q):
    if len(cands) < 2: return cands[0]
    db = R[q]['db_id']
    cc = Counter(exq(s, db)['cols'] for s, _ in cands if exq(s, db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c[0], db) and exq(c[0], db)['cols'] == t] or cands
    return max(cands, key=lambda c: (float(SIGN @ form(c[0])), -c[1]))
def choose(q, cands, prune=True, fallback=False):
    """cands = [(sql, tie_order_idx, ts)];返回 (sql, ts)。"""
    db = R[q]['db_id']
    g = defaultdict(list)
    for j, (s, o, t) in enumerate(cands):
        e = exq(s, db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0][0], cands[0][2]
    if prune and len(g) >= 2:
        H = {j: hit(q, cands[j][0]) for j in range(len(cands))}
        surv = [s for s in g if not all(H[j] for j in g[s])]
        if surv: g = {s: g[s] for s in surv}
    key = lambda s: (len(g[s]), -min(cands[j][1] for j in g[s]))
    s_ = max(g, key=key); mem = g[s_]
    if fallback and s_[0] == ():        # 胜出簇执行结果为空 ⇒ 启用 AST 拆细
        h = defaultdict(list)
        for j, (s, o, t) in enumerate(cands):
            e = exq(s, db)
            if e is not None: h[(e['sig'], ast2(s or '', db))].append(j)
        if h:
            s2 = max(h, key=lambda s: (len(h[s]), -min(cands[j][1] for j in h[s])))
            mem = h[s2]
    pick = stage2([(cands[j][0], cands[j][1]) for j in mem], q)
    j = next(j for j in mem if cands[j][0] == pick[0] and cands[j][1] == pick[1])
    return cands[j][0], cands[j][2]
def build(q, route):
    c = [(SQ[q][i], i, bool(TS[q][i])) for i in range(8)]
    if route and ISNEG[q]:
        if route == 'R1': return [(S96[q], -1, bool(T96[q]))]
        if route == 'R2': return c + [(S96[q], 8, bool(T96[q]))]
        if route == 'R3': return [(S96[q], 0, bool(T96[q]))] + c[1:]
    return c
def run(prune, route, fallback):
    sq, ts = [], []
    for q in range(N):
        s, t = choose(q, build(q, route), prune, fallback)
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
CFG = [('A 现部署(不剪枝/无路由/无回退)', False, None, False),
       ('B + train 剪枝', True, None, False),
       ('C B + 否定路由 R1 直取', True, 'R1', False),
       ('D B + 否定路由 R2 入池', True, 'R2', False),
       ('E B + 否定路由 R3 替换', True, 'R3', False),
       ('F B + 空簇 AST 回退', True, None, True),
       ('★G B + R2 路由 + 空簇 AST 回退', True, 'R2', True)]
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
res = {}
for nm, pr, rt, fb in CFG:
    sqls, v = run(pr, rt, fb)
    res[nm] = (official(sqls, nm.split()[0]), v)
print(f'\n=== 官方六指标 ===')
print(f'  {"配置":32s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, (m, v) in res.items():
    print(f'  {nm:32s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
mb = res['A 现部署(不剪枝/无路由/无回退)'][0]
print(f'\n  {"相对现部署":32s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, (m, v) in res.items():
    if nm.startswith('A '): continue
    print(f'  {nm:32s} ' + ' '.join(f'{m[c]-mb[c]:+7.2f}' for c in cols))
b = res['A 现部署(不剪枝/无路由/无回退)'][1]
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
print(f'\n  {"配置":32s} {"赢/输":>9s} {"95%CI(QM-TS)":>18s} {"P(Δ>0)":>7s}')
for nm, (m, v) in res.items():
    if nm.startswith('A '): continue
    w = int(((v == 1) & (b == 0)).sum()); l = int(((v == 0) & (b == 1)).sum())
    d = v - b; byd = defaultdict(list)
    for q in range(N): byd[DID[q]].append(d[q])
    o = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(byd[x]) for x in smp) / max(sum(len(byd[x]) for x in smp), 1))
    o = np.array(o)
    print(f'  {nm:32s} {w:4d}/{l:<4d} '
          f'[{np.percentile(o,2.5):+6.2f},{np.percentile(o,97.5):+6.2f}] {100*(o>0).mean():6.1f}%')
# 回退触发面
nfb = sum(1 for q in range(N)
          if (lambda g: g and max(g, key=lambda s: (len(g[s]), -min(g[s])))[0] == ())(
              (lambda: (lambda d: d)({k: v for k, v in
               ((exq(SQ[q][i], R[q]['db_id'])['sig'] if exq(SQ[q][i], R[q]['db_id']) else None,
                 [i]) for i in range(8)) if k is not None}))()))
print(f'\n  空簇回退的触发面:胜出簇为空结果的轮次 ≈ {nfb}')
