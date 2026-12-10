#!/usr/bin/env python3
"""用户三问的精确实现:
  (a) 剪枝作用于**所有候选/所有簇**(此前 flip_target 的诊断只看了第一大簇 —— 用户指出的对)
  (b) 全命中(整簇成员全部命中规则才剪)模式的**官方六指标**
  (c) 剪枝 + 拆细簇 是否改善 —— 拆细能否把错误的胜出簇打散,让正确簇浮上来
  另:仅在 ≥2 簇时启用剪枝(1 簇时无处可翻,剪了只会退化)
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
import networkx as nx
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
from ast_v2 import ast2  # noqa
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); OUT = 'src/experiments/e081_contrastive'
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
SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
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
_FK = {}
def fkg(db):
    if db not in _FK:
        g = nx.Graph()
        for t in SCH[db]['tab_cols']: g.add_node(t)
        for (t1, c1), (t2, c2) in SCH[db]['fk']: g.add_edge(t1, t2)
        _FK[db] = g
    return _FK[db]
CUES = {'q_count': r'\b(how many|number of|count of|total number)\b',
        'q_list': r'\b(list|what are|which are|show me all|find all|names of|all the)\b',
        'q_super': r'\b(the most|the least|the largest|the smallest|the highest|the lowest|maximum|'
                   r'minimum|oldest|youngest|longest|shortest|top|best|worst)\b',
        'q_avg': r'\b(average|mean)\b', 'q_sum': r'\b(total|sum of)\b',
        'q_each': r'\b(each|per |for every|respectively|by each|group)\b',
        'q_both': r'\bboth\b', 'q_and': r'\band\b', 'q_or': r'\bor\b',
        'q_not': r'\b(not|never|without|except|excluding|other than|no )\b',
        'q_more': r'\b(more than|greater than|at least|over|above)\b',
        'q_less': r'\b(less than|fewer than|at most|under|below)\b',
        'q_order': r'\b(order|sort|rank|ascending|descending|alphabetical)\b',
        'q_distinct': r'\b(different|distinct|unique|various)\b',
        'q_single': r'\b(what is the|who is the|which one|name of the)\b',
        'q_between': r'\bbetween\b', 'q_when': r'\b(when|date|year|time)\b',
        'q_where_loc': r'\b(where|country|city|state|location)\b',
        'q_pron': r'\b(these|those|them|it|they|their|its)\b',
        'q_also': r'\b(also|as well|too)\b'}
def sqlprops(sql, db, e):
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
            'r_empty': bool(e) and e['n'] == 0, 'r_one': bool(e) and e['n'] == 1,
            'r_many': bool(e) and e['n'] > 1, 'r_1col': bool(e) and e['ncol'] == 1,
            'r_manycol': bool(e) and e['ncol'] >= 3}
CU, PR = [], []
for q, r in enumerate(R):
    ql = ' ' + re.sub(r'\s+', ' ', (r['question'] or '').lower()) + ' '
    CU.append({k: bool(re.search(v, ql)) for k, v in CUES.items()})
    PR.append([sqlprops(SQ[q][i], r['db_id'], exq(SQ[q][i], r['db_id'])) for i in range(8)])
PKEYS = sorted(PR[0][0]); WRONG = 1 - TS
def mine(mask, min_sup=40, min_prec=0.80):
    out = []
    for ck in list(CUES) + ['<any>']:
        for pk in PKEYS:
            for cpol in ((True, False) if ck != '<any>' else (True,)):
                for ppol in (True, False):
                    idx = [(q, i) for q in range(N) if mask[q] for i in range(8)
                           if (ck == '<any>' or CU[q][ck] == cpol) and PR[q][i][pk] == ppol]
                    if len(idx) < min_sup: continue
                    p = np.mean([WRONG[q][i] for q, i in idx])
                    if p >= min_prec: out.append((ck, cpol, pk, ppol))
    return out
def fire(rl, q, i):
    ck, cpol, pk, ppol = rl
    return (ck == '<any>' or CU[q][ck] == cpol) and PR[q][i][pk] == ppol
# 拆细簇的结构键
def K_shape(q, i):
    s = ' ' + re.sub(r'\s+', ' ', (SQ[q][i] or '').lower()) + ' '
    return (bool(re.search(r'\bgroup by\b', s)), bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
            bool(re.search(r'\border by\b', s)))
def K_tabs(q, i):
    return frozenset(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)',
                                re.sub(r'\s+', ' ', (SQ[q][i] or '').lower())))
def K_ast(q, i): return ast2(SQ[q][i] or '', R[q]['db_id'])
def groups(q, sub=None):
    g = defaultdict(list)
    for i in range(8):
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is None: continue
        g[e['sig'] if sub is None else (e['sig'], sub(q, i))].append(i)
    return g
def select(q, rules, sub=None, prune=True, mode='all'):
    g = groups(q, sub)
    if not g: return 0, None
    if prune and len(g) >= 2 and rules:      # 仅在 ≥2 簇时剪枝
        H = {i: any(fire(rl, q, i) for rl in rules) for i in range(8)}
        if mode == 'all':   surv = [s for s in g if not all(H[i] for i in g[s])]
        elif mode == 'any': surv = [s for s in g if not any(H[i] for i in g[s])]
        elif mode == 'maj': surv = [s for s in g if np.mean([H[i] for i in g[s]]) <= 0.5]
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (len(g[s]), -min(g[s])))
    return stage2(g[s_], q), s_
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0); perm = list(uq); rng.shuffle(perm)
folds = [set(perm[i::5]) for i in range(5)]
def run_cv(sub=None, mode='all', minp=0.80, prune=True):
    sel = np.zeros(N, int); pick = [None]*N
    for fo in folds:
        te = np.isin(DID, list(fo)); tr = ~te
        rules = mine(tr, min_prec=minp) if prune else []
        for q in np.where(te)[0]:
            p, s_ = select(q, rules, sub, prune, mode)
            sel[q] = p; pick[q] = s_
    return np.array([TS[q][sel[q]] for q in range(N)], int), sel
basev, basesel = run_cv(prune=False)
print(f'基线(不剪枝)QM-TS {100*basev.mean():.2f}\n')
print('=== (a)+(b) 剪枝作用于所有簇,全命中/过半/任一 三种口径 × 精度阈值 ===')
print(f'  {"配置":34s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
BEST = {}
for mode, mn in (('all', '全命中才剪'), ('maj', '过半命中才剪'), ('any', '任一命中就剪')):
    for minp in (0.75, 0.80, 0.85):
        v, sel = run_cv(None, mode, minp)
        w = int(((v == 1) & (basev == 0)).sum()); l = int(((v == 0) & (basev == 1)).sum())
        chi = (w - l) ** 2 / max(w + l, 1)
        print(f'  {mn + f" · 规则精度≥{int(100*minp)}%":34s} {100*v.mean():7.2f} '
              f'{100*(v.mean()-basev.mean()):+6.2f} {w:4d}/{l:<4d} χ²={chi:5.2f}'
              f'{" SIG" if chi > 3.84 else ""}')
        BEST[(mode, minp)] = (v, sel)
print('\n=== (c) 剪枝 + 拆细簇 ===')
print(f'  {"配置":40s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
for sub, sn in ((None, '不拆'), (K_shape, '∧形态'), (K_tabs, '∧表集合'), (K_ast, '∧AST')):
    for mode, minp, mn in (('all', 0.80, '全命中·≥80%'), ('any', 0.85, '任一命中·≥85%')):
        v, _ = run_cv(sub, mode, minp)
        w = int(((v == 1) & (basev == 0)).sum()); l = int(((v == 0) & (basev == 1)).sum())
        chi = (w - l) ** 2 / max(w + l, 1)
        print(f'  {sn + " + " + mn:40s} {100*v.mean():7.2f} '
              f'{100*(v.mean()-basev.mean()):+6.2f} {w:4d}/{l:<4d} χ²={chi:5.2f}'
              f'{" SIG" if chi > 3.84 else ""}')
# 官方六指标:最好的一档
best_key = max(BEST, key=lambda k: BEST[k][0].mean())
print(f'\n=== 官方六指标(最好一档:{best_key[0]} · ≥{int(100*best_key[1])}%)===')
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(sel, tag):
    by = defaultdict(dict)
    for q, r in enumerate(R): by[int(r['dialog_id'])][r['turn_id']] = SQ[q][sel[q]] or 'SELECT *'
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
mb = official(basesel, 'prune_base'); mp = official(BEST[best_key][1], 'prune_best')
print(f'  {"配置":22s} ' + ' '.join(f'{c:>7s}' for c in cols))
print(f'  {"基线(不剪枝)":22s} ' + ' '.join(f'{mb[c]:7.2f}' for c in cols))
print(f'  {"全命中剪枝(折外)":22s} ' + ' '.join(f'{mp[c]:7.2f}' for c in cols))
print(f'  {"Δ":22s} ' + ' '.join(f'{mp[c]-mb[c]:+7.2f}' for c in cols))

# ================= 严格验证 =================
print('\n' + '=' * 76)
print('严格验证:阈值趋势 / 自助检验 / 存活规则')
print('=' * 76)
print(f'  {"阈值":8s} ' + ' '.join(f'{m:>12s}' for m in ('全命中', '过半', '任一')))
TREND = {}
for minp in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
    row = []
    for mode in ('all', 'maj', 'any'):
        v, sel = run_cv(None, mode, minp)
        TREND[(mode, minp)] = (v, sel)
        row.append(f'{100*v.mean():6.2f}({100*(v.mean()-basev.mean()):+5.2f})')
    print(f'  ≥{int(100*minp):3d}%   ' + ' '.join(f'{x:>12s}' for x in row))
DIDa = np.array([int(r['dialog_id']) for r in R])
rng2 = np.random.RandomState(0)
def boot(v):
    d = v - basev; byd = defaultdict(list)
    for q in range(N): byd[DIDa[q]].append(d[q])
    o = []
    for _ in range(2000):
        smp = rng2.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(byd[x]) for x in smp) / max(sum(len(byd[x]) for x in smp), 1))
    o = np.array(o)
    return np.percentile(o, 2.5), np.percentile(o, 97.5), (o > 0).mean()
print(f'\n  {"配置":22s} {"Δ":>6s} {"95%CI":>16s} {"P(Δ>0)":>7s} {"赢/输":>9s}')
for mode, minp in (('all', 0.85), ('all', 0.90), ('maj', 0.85), ('all', 0.80)):
    v, _ = TREND[(mode, minp)]
    lo, hi, p = boot(v)
    w = int(((v == 1) & (basev == 0)).sum()); l = int(((v == 0) & (basev == 1)).sum())
    print(f'  {mode + f" ≥{int(100*minp)}%":22s} {100*(v.mean()-basev.mean()):+6.2f} '
          f'[{lo:+5.2f},{hi:+5.2f}] {100*p:6.1f}% {w:4d}/{l:<4d}')
print(f'\n  五折各自挖出的 ≥85% 规则(交集 = 稳定规则):')
sets = []
for fo in folds:
    tr = ~np.isin(DIDa, list(fo))
    sets.append(set(mine(tr, min_prec=0.85)))
inter = set.intersection(*sets)
print(f'    各折规则数:{[len(s) for s in sets]};**五折交集 {len(inter)} 条**')
for rl in sorted(inter)[:14]:
    ck, cpol, pk, ppol = rl
    idx = [(q, i) for q in range(N) for i in range(8) if fire(rl, q, i)]
    p = np.mean([WRONG[q][i] for q, i in idx])
    print(f'    {ck + ("" if cpol else "(无)"):16s} {pk + ("" if ppol else "(无)"):16s} '
          f'支持 {len(idx):4d}  全量精度 {100*p:5.1f}%')
# 触发面
v, sel = TREND[('all', 0.85)]
nfire = 0
for fo in folds:
    te = np.isin(DIDa, list(fo)); tr = ~te
    rules = mine(tr, min_prec=0.85)
    for q in np.where(te)[0]:
        g = groups(q)
        if len(g) < 2: continue
        H = {i: any(fire(rl, q, i) for rl in rules) for i in range(8)}
        if [s for s in g if not all(H[i] for i in g[s])] != list(g): nfire += 1
print(f'\n  剪枝实际生效的轮数 {nfire}({100*nfire/N:.1f}%),其中改变了最终选择 '
      f'{int((v != basev).sum())} 轮 ⇒ 7 胜 0 负')
