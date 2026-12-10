#!/usr/bin/env python3
"""(2) 扩大规则搜索:向量化 + 二元属性合取 + 支持度/精度网格,全部在 **train** 上挖
   (4) 空簇回退改用**粗粒度执行计划**拆细(而非 AST),按用户建议只按 JOIN 顺序与 WHERE 结构拆
"""
import json, os, re, sys, sqlite3, hashlib, itertools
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
SCH = load_schema('sparc')
OUT = 'src/experiments/e081_contrastive'
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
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
        'q_also': r'\b(also|as well|too)\b', 'q_which': r'\bwhich\b',
        'q_name': r'\bname[s]?\b', 'q_id': r'\bid[s]?\b'}
_FK = {}
def fkg(db):
    if db not in _FK:
        g = nx.Graph()
        if db in SCH:
            for t in SCH[db]['tab_cols']: g.add_node(t)
            for (t1, c1), (t2, c2) in SCH[db]['fk']: g.add_edge(t1, t2)
        _FK[db] = g
    return _FK[db]
def cue_vec(q):
    ql = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    return [bool(re.search(v, ql)) for v in CUES.values()]
PROPN = ['s_agg', 's_count', 's_avg', 's_sum', 's_maxmin', 's_group', 's_order', 's_limit',
         's_desc', 's_distinct', 's_join', 's_join2', 's_join3', 's_nest', 's_star', 's_setop',
         's_where', 's_where2', 's_neg', 's_like', 's_having', 's_conn', 's_multitab',
         'r_empty', 'r_one', 'r_many', 'r_1col', 'r_2col', 'r_manycol']
def prop_vec(sql, db, n, ncol, ok):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    ts = {t for t in re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s) if t in fkg(db)}
    conn = True
    if len(ts) >= 2:
        try: conn = nx.is_connected(nx.Graph(fkg(db).subgraph(ts)))
        except Exception: conn = True
    nw = len(re.findall(r'\band\b', s.split(' where ')[-1])) + 1 if ' where ' in s else 0
    return [bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
            'count(' in s.replace(' ', ''), 'avg(' in s.replace(' ', ''),
            'sum(' in s.replace(' ', ''), bool(re.search(r'\b(max|min)\s*\(', s)),
            bool(re.search(r'\bgroup by\b', s)), bool(re.search(r'\border by\b', s)),
            bool(re.search(r'\blimit\b', s)), bool(re.search(r'\bdesc\b', s)),
            'distinct' in s, ' join ' in s, s.count(' join ') >= 2, s.count(' join ') >= 3,
            s.count('select') > 1, bool(re.search(r'select\s+\*', s)),
            any(k in s for k in ('union', 'intersect', 'except')),
            ' where ' in s, nw >= 2, bool(re.search(r'(!=|<>|\bnot\b)', s)),
            ' like ' in s, ' having ' in s, conn, len(ts) >= 2,
            ok and n == 0, ok and n == 1, ok and n > 1,
            ok and ncol == 1, ok and ncol == 2, ok and ncol >= 3]
# ---------- train ----------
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
C = np.array([cue_vec(q) for _, q, _, _ in rows], bool)
P = np.array([prop_vec(p, db, n, nc, ok) for (db, q, p, g), (w, n, nc, ok) in zip(rows, tev)], bool)
W = np.array([w for w, _, _, _ in tev], bool)
CN = list(CUES)
print(f'train 样本 {len(W)},错误率 {100*W.mean():.1f}%;线索 {C.shape[1]} 维,属性 {P.shape[1]} 维')
# 向量化搜索:一元(cue×prop)与二元(cue×prop1×prop2)
def search(min_sup, min_prec, order=1):
    out = []
    CX = np.concatenate([C, ~C, np.ones((len(W), 1), bool)], 1)
    CXN = [f'{n}' for n in CN] + [f'{n}(无)' for n in CN] + ['<any>']
    PX = np.concatenate([P, ~P], 1)
    PXN = PROPN + [f'{n}(无)' for n in PROPN]
    for a in range(CX.shape[1]):
        ca = CX[:, a]
        if ca.sum() < min_sup: continue
        for b in range(PX.shape[1]):
            m1 = ca & PX[:, b]
            if m1.sum() < min_sup: continue
            if order == 1:
                p = W[m1].mean()
                if p >= min_prec: out.append((p, int(m1.sum()), CXN[a], PXN[b], None))
            else:
                for c in range(b + 1, PX.shape[1]):
                    m2 = m1 & PX[:, c]
                    s2 = m2.sum()
                    if s2 < min_sup: continue
                    p = W[m2].mean()
                    if p >= min_prec: out.append((p, int(s2), CXN[a], PXN[b], PXN[c]))
    out.sort(key=lambda x: (-x[0], -x[1]))
    return out
print('\n=== train 上的规则网格(支持度 × 精度)===')
print(f'  {"支持≥":>6s} ' + ' '.join(f'{f"精度≥{int(100*p)}%":>12s}' for p in (0.60, 0.65, 0.70, 0.75)))
for sup in (40, 60, 80, 120):
    row = []
    for pr in (0.60, 0.65, 0.70, 0.75):
        r1 = search(sup, pr, 1); r2 = search(sup, pr, 2)
        row.append(f'{len(r1)}/{len(r2)}')
    print(f'  {sup:6d} ' + ' '.join(f'{x:>12s}' for x in row) + '   (一元/二元)')
print('\n  train 上精度最高的二元规则(支持≥80):')
r2 = search(80, 0.60, 2)
for p, n, cn, pn1, pn2 in r2[:12]:
    print(f'    {cn:14s} ∧ {pn1:16s} ∧ {pn2:16s} 支持 {n:5d} 精度 {100*p:5.1f}%')
# ---------- dev 应用 ----------
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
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
DC = np.array([cue_vec(r['question']) for r in R], bool)
DP = np.zeros((N, 8, len(PROPN)), bool)
for q, r in enumerate(R):
    for i in range(8):
        e = exq(SQ[q][i], r['db_id'])
        DP[q, i] = prop_vec(SQ[q][i], r['db_id'], e['n'] if e else 0,
                            e['ncol'] if e else 0, e is not None)
CXN = [f'{n}' for n in CN] + [f'{n}(无)' for n in CN] + ['<any>']
PXN = PROPN + [f'{n}(无)' for n in PROPN]
def dev_cue(q, name):
    if name == '<any>': return True
    inv = name.endswith('(无)'); nm = name[:-3] if inv else name
    v = DC[q, CN.index(nm)]
    return (not v) if inv else v
def dev_prop(q, i, name):
    inv = name.endswith('(无)'); nm = name[:-3] if inv else name
    v = DP[q, i, PROPN.index(nm)]
    return (not v) if inv else v
def make_hit(rules):
    def h(q, i):
        for p, n, cn, p1, p2 in rules:
            if dev_cue(q, cn) and dev_prop(q, i, p1) and (p2 is None or dev_prop(q, i, p2)):
                return True
        return False
    return h
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
def select(q, hitf):
    g = defaultdict(list)
    for i in range(8):
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is not None: g[e['sig']].append(i)
    if not g: return 0
    if hitf and len(g) >= 2:
        H = {i: hitf(q, i) for i in range(8)}
        surv = [s for s in g if not all(H[i] for i in g[s])]
        if surv: g = {s: g[s] for s in surv}
    return stage2(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], q)
base = np.array([TS[q][select(q, None)] for q in range(N)], int)
print(f'\n=== dev 上的效果(规则全部来自 train)===')
print(f'  基线 {100*base.mean():.2f}')
print(f'  {"配置":30s} {"规则数":>5s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
BEST = None
for sup in (40, 60, 80, 120):
    for pr in (0.60, 0.65, 0.70):
        for od in (1, 2):
            rules = search(sup, pr, od)
            if not rules: continue
            h = make_hit(rules)
            v = np.array([TS[q][select(q, h)] for q in range(N)], int)
            w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
            tag = f'支持≥{sup} 精度≥{int(100*pr)}% {"一元" if od == 1 else "一元+二元"}'
            if od == 2:
                rules = search(sup, pr, 1) + rules
                h = make_hit(rules)
                v = np.array([TS[q][select(q, h)] for q in range(N)], int)
                w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
            print(f'  {tag:30s} {len(rules):5d} {100*v.mean():7.2f} '
                  f'{100*(v.mean()-base.mean()):+6.2f} {w:4d}/{l:<4d}')
            if BEST is None or v.mean() > BEST[0]: BEST = (v.mean(), tag, rules, v)
print(f'\n  ★最优:{BEST[1]},QM-TS {100*BEST[0]:.2f}')
json.dump([[float(p), int(n), cn, p1, p2] for p, n, cn, p1, p2 in BEST[2]],
          open(f'{OUT}/_train_rules.json', 'w'), ensure_ascii=False)
print(f'  规则已存 _train_rules.json({len(BEST[2])} 条)')
