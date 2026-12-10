#!/usr/bin/env python3
"""破局四方向:簇级证伪 / 拆细簇 / 换排序依据 / 抛弃簇直接给候选打分。

共同前提(上一节的决定性诊断):**错误候选与正确候选被执行签名绑在同一个簇里**
(簇内 100% 结果相同),而簇是投票的最小单位 ⇒ 任何作用在**候选**粒度的排除/加权,
都改不了**簇**粒度的胜负。被证伪的 849 个候选里 74.0% 就在胜出簇内部。

A 簇级证伪:整簇全员被证伪才排除(94 轮,其中确实全错 34,精度 36.2%);另测按证伪率降权
B 拆细簇:执行签名 ∧ 结构维度,从粗到细扫,找"刚好把对错拆开又不过碎"的粒度
C 换排序依据:簇分 = w1·规模 + w2·(1−证伪率) + w3·多视图一致 + w4·DS 加权和,逐对话 CV
D 抛弃簇:直接给 8 个候选打分(基础质量分/证伪扣分/结构共识加分/执行合理性/抱团惩罚),逐对话 CV
"""
import json, os, re, sys, sqlite3, hashlib, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
import networkx as nx
from t2sql import executor
from mtsql.planning.transition import classify_op
from ast_v2 import ast2  # noqa
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); NAMES = [c['name'] for c in R[0]['cands']]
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
SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
# ---- 预计算:执行/AST/计划/证伪/DS/计划质量 ----
_P = {}
def plan_h(sql, db, quality=False):
    k = (db, sql)
    if k not in _P:
        p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        try:
            con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
            rows = con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall(); con.close()
        except Exception:
            _P[k] = (None, 99.0); return _P[k][1] if quality else _P[k][0]
        st = [re.sub(r'\s+', ' ', re.sub(r'\bas \w+\b', '',
                     re.sub(r'\(~\d+ rows?\)', '', str(x[-1]).lower()))).strip() for x in rows]
        ns = sum(1 for x in st if 'scan' in x); nse = sum(1 for x in st if 'search' in x)
        _P[k] = (hashlib.md5(' | '.join(st).encode()).hexdigest()[:12] if st else 'EMPTY',
                 float(len(st) + ns - 0.5 * nse))
    return _P[k][1] if quality else _P[k][0]
_FK = {}
def fkg(db):
    if db not in _FK:
        g = nx.Graph()
        for t in SCH[db]['tab_cols']: g.add_node(t)
        for (t1, c1), (t2, c2) in SCH[db]['fk']: g.add_edge(t1, t2)
        _FK[db] = g
    return _FK[db]
AGGP = r'\b(count|sum|avg|min|max)\s*\('
def rules(sql, q, db):
    s = re.sub(r'\s+', ' ', (sql or '').lower()); ql = re.sub(r'\s+', ' ', (q or '').lower())
    e = exq(sql, db); hit = set()
    ha = bool(re.search(AGGP, s)); hg = bool(re.search(r'\bgroup by\b', s))
    ho = bool(re.search(r'\border by\b', s)); hl = bool(re.search(r'\blimit\b', s))
    nst = s.count('select') > 1
    if re.search(r'\b(how many|number of|count of|total number)\b', ql) and not ha: hit.add('F1')
    if re.search(r'\b(list|what are|which are|show me all|find all|names of)\b', ql) \
       and e and e['n'] == 1 and not ha and not hl: hit.add('F2')
    if re.search(r'\b(the most|the least|the largest|the smallest|the highest|the lowest|'
                 r'maximum|minimum|oldest|youngest|longest|shortest)\b', ql) \
       and not (ho and hl) and not re.search(r'\b(max|min)\s*\(', s) and not nst: hit.add('F3')
    if re.search(r'\b(average|mean|total (amount|sum))\b', ql) and \
       not re.search(r'\b(avg|sum)\s*\(', s): hit.add('F4')
    if re.search(r'\b(each|per |for every|respectively|by each)\b', ql) and not hg: hit.add('F5')
    if re.search(r'\bboth\b.*\band\b', ql) and 'intersect' not in s and s.count(' and ') < 2:
        hit.add('F6')
    if e and e['ncol'] >= 3 and re.search(r'\b(what is the|who is the|name of the)\b', ql) \
       and not re.search(r'\b(and|,)\b', ql.split('?')[0]): hit.add('F7')
    ts = {t for t in re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s) if t in fkg(db)}
    if len(ts) >= 2:
        try:
            if not nx.is_connected(nx.Graph(fkg(db).subgraph(ts))): hit.add('F8')
        except Exception: pass
    if e and e['n'] == 0 and re.search(r'^\s*(what are all|list all|show all)\b', ql): hit.add('F9')
    return hit
SIG, AST, PLAN, HIT, PQ = [], [], [], [], []
for q, r in enumerate(R):
    db = r['db_id']
    SIG.append([(exq(s, db)['sig'] if exq(s, db) else None) for s in SQ[q]])
    AST.append([ast2(s or '', db) for s in SQ[q]])
    PLAN.append([plan_h(s, db) for s in SQ[q]])
    HIT.append([rules(s, r['question'], db) for s in SQ[q]])
    PQ.append([plan_h(s, db, True) for s in SQ[q]])
OP = np.array([classify_op(r['question']) for r in R])
def groups(q, key=None):
    g = defaultdict(list)
    for i in range(8):
        if SIG[q][i] is None: continue
        g[SIG[q][i] if key is None else (SIG[q][i], key(q, i))].append(i)
    return g
def top(g): return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else []
base = np.array([TS[q][stage2(top(groups(q)), q)] if groups(q) else TS[q][0] for q in range(N)], int)
print(f'基线 QM-TS {100*base.mean():.2f}\n')
# DS 可靠度(EM,无 gold,按查询类型)
def ds_fit():
    S = sorted(set(OP.tolist())); a = {(j, s): 0.7 for j in range(8) for s in S}
    for _ in range(40):
        num = defaultdict(float); den = defaultdict(float)
        for q in range(N):
            g = groups(q)
            if not g: continue
            cs = list(g); K = len(cs)
            lp = {}
            for c in cs:
                v = 0.0
                for j in range(8):
                    vt = next((cc for cc in cs if j in g[cc]), None)
                    if vt is None: continue
                    aj = a[(j, OP[q])]
                    v += np.log(aj if vt == c else max((1 - aj) / max(K - 1, 1), 1e-9))
                lp[c] = v
            m = max(lp.values()); w = {c: np.exp(lp[c] - m) for c in cs}; z = sum(w.values())
            for j in range(8):
                vt = next((cc for cc in cs if j in g[cc]), None)
                if vt is None: continue
                num[(j, OP[q])] += w[vt] / z; den[(j, OP[q])] += 1.0
        na = {k: min(max(num[k] / max(den[k], 1e-9), 0.05), 0.99) for k in a}
        if max(abs(na[k] - a[k]) for k in a) < 1e-5: return na
        a = na
    return a
DS = ds_fit()

# ================= A 簇级证伪 =================
print('=' * 76); print('A 簇级证伪(整簇全员被证伪才动)'); print('=' * 76)
def runA(mode, thr=1.0):
    out = []
    for q in range(N):
        g = groups(q)
        if not g: out.append(TS[q][0]); continue
        def rate(s): return np.mean([1.0 if HIT[q][i] else 0.0 for i in g[s]])
        if mode == 'excl_all':
            cand = [s for s in g if rate(s) < 1.0] or list(g)
            mem = g[max(cand, key=lambda s: (len(g[s]), -min(g[s])))]
        elif mode == 'excl_thr':
            cand = [s for s in g if rate(s) < thr] or list(g)
            mem = g[max(cand, key=lambda s: (len(g[s]), -min(g[s])))]
        elif mode == 'downweight':
            mem = g[max(g, key=lambda s: (len(g[s]) * (1 - thr * rate(s)), -min(g[s])))]
        out.append(TS[q][stage2(mem, q)])
    return np.array(out, int)
def rep(nm, v):
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:44s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
rep('整簇全员被证伪 → 排除该簇', runA('excl_all'))
for t in (0.5, 0.67, 0.75):
    rep(f'簇内证伪率 ≥{t:.2f} → 排除该簇', runA('excl_thr', t))
for t in (0.3, 0.5, 1.0):
    rep(f'簇分 = 规模 ×(1−{t}×证伪率)', runA('downweight', t))

# ================= B 拆细簇 =================
print('\n' + '=' * 76); print('B 拆细簇:执行签名 ∧ 结构维度(从粗到细)'); print('=' * 76)
def K_tabs(q, i):
    return frozenset(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)',
                                re.sub(r'\s+', ' ', (SQ[q][i] or '').lower())))
def K_njoin(q, i): return re.sub(r'\s+', ' ', (SQ[q][i] or '').lower()).count(' join ')
def K_nest(q, i): return re.sub(r'\s+', ' ', (SQ[q][i] or '').lower()).count('select') > 1
def K_shape(q, i):
    s = re.sub(r'\s+', ' ', (SQ[q][i] or '').lower())
    return (bool(re.search(r'\bgroup by\b', s)), bool(re.search(AGGP, s)),
            bool(re.search(r'\border by\b', s)))
def K_proj(q, i):
    m = re.search(r' select (?:distinct )?(.*?) from ',
                  ' ' + re.sub(r'\s+', ' ', (SQ[q][i] or '').lower()) + ' ')
    return tuple(sorted(re.sub(r'^t\d+\.', '', x.strip()) for x in m.group(1).split(','))) if m else ()
def K_plan(q, i): return PLAN[q][i]
def K_ast(q, i): return AST[q][i]
for nm, kf in (('∧ 表集合', K_tabs), ('∧ join 数', K_njoin), ('∧ 是否嵌套', K_nest),
               ('∧ 形态(group/agg/order)', K_shape), ('∧ 投影列', K_proj),
               ('∧ 执行计划', K_plan), ('∧ AST 规范形(最细)', K_ast)):
    g0 = [len(groups(q, kf)) for q in range(N)]
    v = np.array([TS[q][stage2(top(groups(q, kf)), q)] if groups(q, kf) else TS[q][0]
                  for q in range(N)], int)
    rep(f'{nm}(平均簇数 {np.mean(g0):.2f})', v)

# ================= C 换排序依据 =================
print('\n' + '=' * 76); print('C 换排序依据:簇综合置信度(逐对话 5 折 CV)'); print('=' * 76)
def cluster_feats(q, s, g):
    mem = g[s]
    fr = np.mean([1.0 if HIT[q][i] else 0.0 for i in mem])
    a2 = set(top({k: v for k, v in
                  ((AST[q][i], [j for j in range(8) if AST[q][j] == AST[q][i]]) for i in range(8)
                   if SIG[q][i] is not None)}))
    a3 = set(top({k: v for k, v in
                  ((PLAN[q][i], [j for j in range(8) if PLAN[q][j] == PLAN[q][i]]) for i in range(8)
                   if SIG[q][i] is not None)}))
    mv = 1 + int(bool(set(mem) & a2)) + int(bool(set(mem) & a3))
    dsw = sum(DS[(i, OP[q])] for i in mem)
    return np.array([len(mem), 1 - fr, mv, dsw, np.mean([PQ[q][i] for i in mem]),
                     float(min(mem))], float)
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0); perm = list(uq); rng.shuffle(perm)
folds = [set(perm[i::5]) for i in range(5)]
X, Y, Q, GRP = [], [], [], []
for q in range(N):
    g = groups(q)
    if len(g) < 2: continue
    for s in g:
        X.append(cluster_feats(q, s, g)); Y.append(any(TS[q][i] for i in g[s]))
        Q.append(q); GRP.append(DID[q])
X = np.array(X); Y = np.array(Y, int); Q = np.array(Q); GRP = np.array(GRP)
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    oof = np.zeros(len(Y))
    for tr, te in GroupKFold(n_splits=5).split(X, Y, groups=GRP):
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=3,
                                           random_state=0).fit(X[tr], Y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    sc = defaultdict(dict)
    for j, q in enumerate(Q): sc[q][j] = oof[j]
    v = []
    for q in range(N):
        g = groups(q)
        if not g: v.append(TS[q][0]); continue
        if len(g) < 2: v.append(TS[q][stage2(top(g), q)]); continue
        keys = list(g); jj = [j for j in sc[q]]
        best = max(range(len(keys)), key=lambda k: sc[q][sorted(jj)[k]])
        v.append(TS[q][stage2(g[keys[best]], q)])
    rep('学习式簇置信度(折外,6 维)', np.array(v, int))
except Exception as e:
    print('  sklearn 不可用:', e)
# 手工线性组合(无拟合)
for nm, wv in (('规模 + 0.5×(1−证伪率)', (1, .5, 0, 0, 0)), ('规模 + 0.5×多视图', (1, 0, .5, 0, 0)),
               ('DS 加权和(替代数人头)', (0, 0, 0, 1, 0)),
               ('规模 + 0.3×(1−证伪率) + 0.3×多视图', (1, .3, .3, 0, 0)),
               ('DS 加权和 + 0.5×(1−证伪率)', (0, .5, 0, 1, 0))):
    v = []
    for q in range(N):
        g = groups(q)
        if not g: v.append(TS[q][0]); continue
        def sc_(s):
            f = cluster_feats(q, s, g)
            return (wv[0]*f[0] + wv[1]*f[1] + wv[2]*f[2] + wv[3]*f[3], -min(g[s]))
        v.append(TS[q][stage2(g[max(g, key=sc_)], q)])
    rep(nm, np.array(v, int))

# ================= D 抛弃簇,直接给候选打分 =================
print('\n' + '=' * 76); print('D 抛弃簇:直接给 8 个候选打分(用户的五维打分体系)'); print('=' * 76)
def cand_feats(q, i):
    same_sig = sum(1 for j in range(8) if SIG[q][j] is not None and SIG[q][j] == SIG[q][i])
    same_ast = sum(1 for j in range(8) if AST[q][j] == AST[q][i])
    return np.array([DS[(i, OP[q])], -len(HIT[q][i]), same_ast, -PQ[q][i],
                     same_sig, 1.0 / max(same_sig, 1), float(i)], float)
for nm, wv in (('★用户配比:质量+证伪扣分+AST共识+计划+抱团惩罚', (1, .3, .1, .05, 0, .2)),
               ('只用 DS 质量分', (1, 0, 0, 0, 0, 0)),
               ('DS + 证伪扣分', (1, .3, 0, 0, 0, 0)),
               ('DS + AST 共识', (1, 0, .1, 0, 0, 0)),
               ('DS + 签名共识(=回到数人头)', (1, 0, 0, 0, .1, 0))):
    v = []
    for q in range(N):
        live = [i for i in range(8) if SIG[q][i] is not None] or list(range(8))
        f = {i: cand_feats(q, i) for i in live}
        v.append(TS[q][max(live, key=lambda i: (float(np.array(wv) @ f[i][:6]), -i))])
    rep(nm, np.array(v, int))
try:
    Xc, Yc, Qc, Gc = [], [], [], []
    for q in range(N):
        for i in range(8):
            if SIG[q][i] is None: continue
            Xc.append(cand_feats(q, i)); Yc.append(TS[q][i]); Qc.append(q); Gc.append(DID[q])
    Xc, Yc, Qc, Gc = np.array(Xc), np.array(Yc), np.array(Qc), np.array(Gc)
    oof = np.zeros(len(Yc))
    for tr, te in GroupKFold(n_splits=5).split(Xc, Yc, groups=Gc):
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=3,
                                           random_state=0).fit(Xc[tr], Yc[tr])
        oof[te] = m.predict_proba(Xc[te])[:, 1]
    byq = defaultdict(list)
    for j, q in enumerate(Qc): byq[q].append(j)
    v = []
    for q in range(N):
        if q not in byq: v.append(TS[q][0]); continue
        j = max(byq[q], key=lambda j: oof[j])
        v.append(Yc[j])
    rep('学习式候选排序(折外,7 维)', np.array(v, int))
except Exception as e:
    print('  sklearn 不可用:', e)
