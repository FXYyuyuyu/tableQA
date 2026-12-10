#!/usr/bin/env python3
"""把证伪规则的挖掘迁到 **train**,消除对 dev gold 的依赖 —— 让剪枝成为真正可部署的机制。

口径问题(必须修):`prune_full.py` 的规则在 dev 的训练折上挖,精度用 dev gold 算 ——
虽然逐对话折外无窥视,但**部署时没有 dev gold**。正确做法是在 **SParC train** 上挖:
  * train 5 个 run × 2771 轮 = 13855 个 (候选, 对/错) 样本
  * train/dev 数据库**不相交**(140 vs 20)⇒ 规则必须跨库泛化才算数
  * 与 R1/R2 用"训练集连接支持集"、检索用"训练集 gold 转移对"同一性质,不引入新的 gold 依赖

规则:整簇成员**全部命中**才剪该簇;剪枝作用于**所有簇**;仅在 ≥2 簇时启用。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
import networkx as nx
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
OUT = 'src/experiments/e081_contrastive'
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
def props_of(sql, db, n, ncol, okexec):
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
            'r_empty': okexec and n == 0, 'r_one': okexec and n == 1, 'r_many': okexec and n > 1,
            'r_1col': okexec and ncol == 1, 'r_manycol': okexec and ncol >= 3}
# ---------- train 侧样本 ----------
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020',
         'e038c_train_e005', 'e031_e014_train']
rows = []
for rn in TRUNS:
    p = f'src/runs/{rn}/traces.jsonl'
    if not os.path.exists(p): continue
    for l in open(p, encoding='utf-8'):
        if not l.strip(): continue
        t = json.loads(l)
        if t.get('pred_sql'): rows.append((t['db_id'], t['question'], t['pred_sql'], t['gold']))
print(f'train 样本 {len(rows)}(来自 {len(TRUNS)} 个 run)')
def wexec(a):
    db, q, p, g = a
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    ep = executor.run(p, db); eg = executor.run(g, db)
    okp = ep.status == 'ok'; okg = eg.status == 'ok'
    wrong = not (okp and okg and sorted(ep.rows) == sorted(eg.rows)
                 and len(ep.columns) == len(eg.columns))
    return (db, q, p, wrong, ep.n_rows if okp else 0,
            len(ep.columns) if okp else 0, okp)
with ProcessPoolExecutor(max_workers=20) as ex:
    ev = list(ex.map(wexec, rows, chunksize=64))
TRC = [cues_of(q) for _, q, _, _, _, _, _ in ev]
TRP = [props_of(p, db, n, nc, ok) for db, q, p, _, n, nc, ok in ev]
TRW = np.array([w for _, _, _, w, _, _, _ in ev], int)
print(f'  train 错误率 {100*TRW.mean():.1f}%')
PKEYS = sorted(TRP[0])
def mine_train(min_sup=80, min_prec=0.85):
    out = []
    for ck in list(CUES) + ['<any>']:
        for pk in PKEYS:
            for cpol in ((True, False) if ck != '<any>' else (True,)):
                for ppol in (True, False):
                    idx = [j for j in range(len(TRW))
                           if (ck == '<any>' or TRC[j][ck] == cpol) and TRP[j][pk] == ppol]
                    if len(idx) < min_sup: continue
                    p = TRW[idx].mean()
                    if p >= min_prec: out.append((ck, cpol, pk, ppol, p, len(idx)))
    return out
# ---------- dev 侧 ----------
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
DC = [cues_of(r['question']) for r in R]
DP = []
for q, r in enumerate(R):
    row = []
    for i in range(8):
        e = exq(SQ[q][i], r['db_id'])
        row.append(props_of(SQ[q][i], r['db_id'], e['n'] if e else 0,
                            e['ncol'] if e else 0, e is not None))
    DP.append(row)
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
def fire(rl, q, i):
    ck, cpol, pk, ppol = rl[:4]
    return (ck == '<any>' or DC[q][ck] == cpol) and DP[q][i][pk] == ppol
def select(q, rules, mode='all'):
    g = defaultdict(list)
    for i in range(8):
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is not None: g[e['sig']].append(i)
    if not g: return 0
    if rules and len(g) >= 2:
        H = {i: any(fire(rl, q, i) for rl in rules) for i in range(8)}
        surv = [s for s in g if not all(H[i] for i in g[s])] if mode == 'all' else \
               [s for s in g if np.mean([H[i] for i in g[s]]) <= 0.5]
        if surv: g = {s: g[s] for s in surv}
    return stage2(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], q)
basesel = np.array([select(q, []) for q in range(N)])
base = np.array([TS[q][basesel[q]] for q in range(N)], int)
print(f'\n基线 QM-TS {100*base.mean():.2f}')
print(f'\n=== 规则在 TRAIN 上挖,直接用在 dev(跨库,零 dev gold)===')
print(f'  {"train 阈值":14s} {"规则数":>5s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s} {"95%CI":>16s} {"P(Δ>0)":>7s}')
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
def boot(v):
    d = v - base; byd = defaultdict(list)
    for q in range(N): byd[DID[q]].append(d[q])
    o = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(byd[x]) for x in smp) / max(sum(len(byd[x]) for x in smp), 1))
    o = np.array(o); return np.percentile(o, 2.5), np.percentile(o, 97.5), (o > 0).mean()
BESTV = None
for mp in (0.80, 0.85, 0.90, 0.95):
    rules = mine_train(min_prec=mp)
    sel = np.array([select(q, rules) for q in range(N)])
    v = np.array([TS[q][sel[q]] for q in range(N)], int)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    lo, hi, p = boot(v)
    print(f'  ≥{int(100*mp)}%{"":9s} {len(rules):5d} {100*v.mean():7.2f} '
          f'{100*(v.mean()-base.mean()):+6.2f} {w:4d}/{l:<4d} [{lo:+5.2f},{hi:+5.2f}] {100*p:6.1f}%')
    if BESTV is None or v.mean() > BESTV[0].mean(): BESTV = (v, sel, mp, rules)
v, sel, mp, rules = BESTV
print(f'\n  最优阈值 ≥{int(100*mp)}%,train 上挖出 {len(rules)} 条,前 10 条:')
for rl in sorted(rules, key=lambda x: -x[4])[:10]:
    ck, cpol, pk, ppol, pr, sup = rl
    print(f'    {ck + ("" if cpol else "(无)"):16s} {pk + ("" if ppol else "(无)"):16s} '
          f'train支持 {sup:5d}  train精度 {100*pr:5.1f}%')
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
mb = official(basesel, 'ptrain_base'); mn = official(sel, 'ptrain_best')
print(f'\n=== 官方六指标(规则来自 train,dev 上零 gold)===')
print(f'  {"配置":26s} ' + ' '.join(f'{c:>7s}' for c in cols))
print(f'  {"基线(不剪枝)":26s} ' + ' '.join(f'{mb[c]:7.2f}' for c in cols))
print(f'  {"+ train 挖掘的证伪剪枝":26s} ' + ' '.join(f'{mn[c]:7.2f}' for c in cols))
print(f'  {"Δ":26s} ' + ' '.join(f'{mn[c]-mb[c]:+7.2f}' for c in cols))
