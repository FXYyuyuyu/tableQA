#!/usr/bin/env python3
"""三件事一起结算:
  A e096 否定感知检索(生成端干预)的效果
  B 剪枝作用于**所有候选/所有簇**时:dev 挖掘规则 vs train 挖掘规则,各阈值下的 TS
  C 剪枝 × 拆细簇 的完整六指标,并验证机制:拆细能否压低错误的胜出簇而不伤正确的第二大簇
"""
import json, os, re, sys, itertools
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
N = len(R); SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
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
# ================= A e096 =================
print('=' * 76); print('A e096 否定感知检索(生成端干预)'); print('=' * 76)
neg96 = {}
for l in open('src/runs/e096_negretr/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); neg96[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
KEY = [(r['dialog_id'], r['turn_id']) for r in R]
def w96(a):
    k, db, gold = a
    raw = neg96.get(k, '')
    try: s = repair(raw, db) if raw else ''
    except Exception: s = raw
    return (s, bool(ex_correct(s, gold, db)) if s else False)
with ProcessPoolExecutor(max_workers=20) as ex:
    o96 = list(ex.map(w96, [(k, r['db_id'], r['gold']) for k, r in zip(KEY, R)], chunksize=16))
S96 = [x[0] for x in o96]; T96 = np.array([x[1] for x in o96], int)
isneg = np.array([bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' '))
                  for r in R])
e055 = TS[:, 0]
print(f'  {"":26s} {"否定轮(46)":>11s} {"非否定(1157)":>12s} {"全量":>7s}')
print(f'  {"e055 本地原版":26s} {100*e055[isneg].mean():11.2f} {100*e055[~isneg].mean():12.2f} '
      f'{100*e055.mean():7.2f}')
print(f'  {"e091 API 原版(同源基线)":26s} ', end='')
api = {}
for l in open('src/runs/e091_api_e055/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); api[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
def wapi(a):
    k, db, gold = a
    raw = api.get(k, '')
    try: s = repair(raw, db) if raw else ''
    except Exception: s = raw
    return bool(ex_correct(s, gold, db)) if s else False
with ProcessPoolExecutor(max_workers=20) as ex:
    TAPI = np.array(list(ex.map(wapi, [(k, r['db_id'], r['gold']) for k, r in zip(KEY, R)],
                                chunksize=16)), int)
print(f'{100*TAPI[isneg].mean():11.2f} {100*TAPI[~isneg].mean():12.2f} {100*TAPI.mean():7.2f}')
print(f'  {"e096 否定感知(API)":26s} {100*T96[isneg].mean():11.2f} {100*T96[~isneg].mean():12.2f} '
      f'{100*T96.mean():7.2f}')
w = int(((T96 == 1) & (TAPI == 0) & isneg).sum()); l = int(((T96 == 0) & (TAPI == 1) & isneg).sum())
print(f'\n  ★同源对照(e096 vs e091 API 原版)否定轮:{100*(T96[isneg].mean()-TAPI[isneg].mean()):+.2f}pp '
      f'(赢{w}/输{l});非否定轮:{100*(T96[~isneg].mean()-TAPI[~isneg].mean()):+.2f}pp')
sq = ' '.join(S96[q].lower() for q in range(N) if isneg[q])
sa = ' '.join((api.get(KEY[q], '') or '').lower() for q in range(N) if isneg[q])
print(f'  否定轮上 SQL 用 EXCEPT/NOT IN 的次数:e096 {sq.count("except")+sq.count("not in")} '
      f'vs e091 {sa.count("except")+sa.count("not in")}')
# ================= B/C 剪枝 =================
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
DC = [cues_of(r['question']) for r in R]
DP = [[props_of(SQ[q][i], R[q]['db_id'],
                (exq(SQ[q][i], R[q]['db_id']) or {}).get('n', 0),
                (exq(SQ[q][i], R[q]['db_id']) or {}).get('ncol', 0),
                exq(SQ[q][i], R[q]['db_id']) is not None) for i in range(8)] for q in range(N)]
PKEYS = sorted(DP[0][0]); DW = 1 - TS
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020',
         'e038c_train_e005', 'e031_e014_train']
rows = []
for rn in TRUNS:
    p = f'src/runs/{rn}/traces.jsonl'
    if not os.path.exists(p): continue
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
def mine(C_, P_, W_, min_sup, min_prec):
    out = []
    for ck in list(CUES) + ['<any>']:
        for pk in PKEYS:
            for cpol in ((True, False) if ck != '<any>' else (True,)):
                for ppol in (True, False):
                    idx = [j for j in range(len(W_))
                           if (ck == '<any>' or C_[j][ck] == cpol) and P_[j][pk] == ppol]
                    if len(idx) < min_sup: continue
                    if W_[idx].mean() >= min_prec: out.append((ck, cpol, pk, ppol))
    return out
def mine_dev(min_prec):
    C_ = [DC[q] for q in range(N) for _ in range(8)]
    P_ = [DP[q][i] for q in range(N) for i in range(8)]
    W_ = DW.reshape(-1)
    return mine(C_, P_, W_, 40, min_prec)
def fire(rl, q, i):
    ck, cpol, pk, ppol = rl
    return (ck == '<any>' or DC[q][ck] == cpol) and DP[q][i][pk] == ppol
def K_shape(q, i):
    s = ' ' + re.sub(r'\s+', ' ', (SQ[q][i] or '').lower()) + ' '
    return (bool(re.search(r'\bgroup by\b', s)), bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
            bool(re.search(r'\border by\b', s)))
def K_tabs(q, i):
    return frozenset(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)',
                                re.sub(r'\s+', ' ', (SQ[q][i] or '').lower())))
def K_ast(q, i): return ast2(SQ[q][i] or '', R[q]['db_id'])
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
def select(q, rules, sub=None):
    g = defaultdict(list)
    for i in range(8):
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is None: continue
        g[e['sig'] if sub is None else (e['sig'], sub(q, i))].append(i)
    if not g: return 0
    if rules and len(g) >= 2:
        H = {i: any(fire(rl, q, i) for rl in rules) for i in range(8)}
        surv = [s for s in g if not all(H[i] for i in g[s])]
        if surv: g = {s: g[s] for s in surv}
    return stage2(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], q)
basesel = np.array([select(q, []) for q in range(N)])
base = np.array([TS[q][basesel[q]] for q in range(N)], int)
print('\n' + '=' * 76); print('B 剪枝作用于所有候选/所有簇:dev 规则 vs train 规则')
print('=' * 76)
print(f'  {"规则来源 · 阈值":26s} {"规则数":>5s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
print(f'  {"不剪枝(基线)":26s} {0:5d} {100*base.mean():7.2f} {0.0:+6.2f}')
SELS = {'base': basesel}
for src, mn in (('dev', 'dev 全量挖掘'), ('train', 'train 挖掘(跨库)')):
    for mp in (0.55, 0.65, 0.75, 0.85):
        rules = mine_dev(mp) if src == 'dev' else \
            mine(TRC, TRP, TRW, 80, mp)
        sel = np.array([select(q, rules) for q in range(N)])
        v = np.array([TS[q][sel[q]] for q in range(N)], int)
        w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
        print(f'  {mn + f" ≥{int(100*mp)}%":26s} {len(rules):5d} {100*v.mean():7.2f} '
              f'{100*(v.mean()-base.mean()):+6.2f} {w:4d}/{l:<4d}')
        SELS[(src, mp)] = sel
print('\n' + '=' * 76); print('C 剪枝 × 拆细簇(train 规则,跨库)')
print('=' * 76)
TR65 = mine(TRC, TRP, TRW, 80, 0.65)
print(f'  train ≥65% 规则 {len(TR65)} 条')
print(f'  {"配置":30s} {"平均簇数":>7s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
for sub, sn in ((None, '不拆'), (K_shape, '∧形态'), (K_tabs, '∧表集合'), (K_ast, '∧AST')):
    for rules, rn in ((([], '无剪枝')), ((TR65, '+train剪枝'))):
        pass
for sub, sn in ((None, '不拆'), (K_shape, '∧形态'), (K_tabs, '∧表集合'), (K_ast, '∧AST')):
    for rules, rn in (([], '无剪枝'), (TR65, '+train剪枝')):
        nc = []
        for q in range(N):
            g = defaultdict(list)
            for i in range(8):
                e = exq(SQ[q][i], R[q]['db_id'])
                if e is not None: g[e['sig'] if sub is None else (e['sig'], sub(q, i))].append(i)
            nc.append(len(g))
        sel = np.array([select(q, rules, sub) for q in range(N)])
        v = np.array([TS[q][sel[q]] for q in range(N)], int)
        w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
        print(f'  {sn + " " + rn:30s} {np.mean(nc):7.2f} {100*v.mean():7.2f} '
              f'{100*(v.mean()-base.mean()):+6.2f} {w:4d}/{l:<4d}')
        SELS[(sn, rn)] = sel
# 机制核查:拆细后,正确答案在非胜出簇的 103 轮里有多少被救回
bad = [q for q in range(N) if not base[q]]
print(f'\n  机制核查:原本"正确答案在非胜出簇"的轮里,拆细后正确簇是否上位')
for sub, sn in ((None, '不拆'), (K_shape, '∧形态'), (K_ast, '∧AST')):
    rec = 0; tot = 0
    for q in range(N):
        g0 = defaultdict(list)
        for i in range(8):
            e = exq(SQ[q][i], R[q]['db_id'])
            if e is not None: g0[e['sig']].append(i)
        if not g0: continue
        t0 = max(g0, key=lambda s: (len(g0[s]), -min(g0[s])))
        if any(TS[q][i] for i in g0[t0]): continue
        if not any(TS[q][i] for i in range(8)): continue
        tot += 1
        g = defaultdict(list)
        for i in range(8):
            e = exq(SQ[q][i], R[q]['db_id'])
            if e is not None: g[e['sig'] if sub is None else (e['sig'], sub(q, i))].append(i)
        t = max(g, key=lambda s: (len(g[s]), -min(g[s])))
        rec += any(TS[q][i] for i in g[t])
    print(f'    {sn:10s} {tot} 轮中救回 {rec}({100*rec/max(tot,1):.1f}%)')
# 官方六指标
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(s_, tag):
    by = defaultdict(dict)
    for q, r in enumerate(R): by[int(r['dialog_id'])][r['turn_id']] = SQ[q][s_[q]] or 'SELECT *'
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
print(f'\n=== 官方六指标 ===')
print(f'  {"配置":30s} ' + ' '.join(f'{c:>7s}' for c in cols))
for key, nm in (('base', '基线(不剪枝不拆细)'),
                (('不拆', '+train剪枝'), '不拆 + train 剪枝'),
                (('∧形态', '+train剪枝'), '∧形态 + train 剪枝'),
                (('∧形态', '无剪枝'), '∧形态 只拆不剪'),
                (('∧AST', '+train剪枝'), '∧AST + train 剪枝')):
    if key not in SELS: continue
    m = official(SELS[key], str(key).replace("'", '').replace(' ', ''))
    print(f'  {nm:30s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
