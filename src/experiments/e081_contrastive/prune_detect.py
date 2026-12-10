#!/usr/bin/env python3
"""用户提案:先去掉对错误簇贡献高的 1–3 个候选,让簇变小、抱团被打散,
再用三个有真实检测信号的机制(证伪 / 多视图 / DS)作用在簇层面。

此前分别测过:**剪枝单独**(全负,第 12/34 节)、**检测单独**(无作用面,第 39 节)。
**两者的组合没测过**,而机制上成立:池小 ⇒ 簇小 ⇒ 分歧轮变多 ⇒ 检测才有地方发力。

本脚本:
  1. 量化"池变小时,检测的作用面是否变大"(平均簇数 / 并列率 / 整簇被证伪率 / 视图分歧率)
  2. 穷举 1–3 个候选的所有剪枝组合(8+28+56=92 种)× 5 种检测机制,全量评测
  3. 对最好的组合做逐对话 5 折 CV(剪枝集合在训练折上选,留出折上评)—— 防止在 dev 上挑运气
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
SH = ['k6', 'k4', 'k8', 'bge', 'nt1', 'nt2', 'iso', 'NL']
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
_P = {}
def plan_h(sql, db):
    k = (db, sql)
    if k not in _P:
        p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        try:
            con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
            rows = con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall(); con.close()
            st = [re.sub(r'\s+', ' ', re.sub(r'\bas \w+\b', '',
                  re.sub(r'\(~\d+ rows?\)', '', str(x[-1]).lower()))).strip() for x in rows]
            _P[k] = hashlib.md5(' | '.join(st).encode()).hexdigest()[:12] if st else 'EMPTY'
        except Exception: _P[k] = None
    return _P[k]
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
    e = exq(sql, db); h = set()
    ha = bool(re.search(AGGP, s)); hg = bool(re.search(r'\bgroup by\b', s))
    ho = bool(re.search(r'\border by\b', s)); hl = bool(re.search(r'\blimit\b', s))
    nst = s.count('select') > 1
    if re.search(r'\b(how many|number of|count of|total number)\b', ql) and not ha: h.add('F1')
    if re.search(r'\b(list|what are|which are|show me all|find all|names of)\b', ql) \
       and e and e['n'] == 1 and not ha and not hl: h.add('F2')
    if re.search(r'\b(the most|the least|the largest|the smallest|the highest|the lowest|'
                 r'maximum|minimum|oldest|youngest|longest|shortest)\b', ql) \
       and not (ho and hl) and not re.search(r'\b(max|min)\s*\(', s) and not nst: h.add('F3')
    if re.search(r'\b(average|mean|total (amount|sum))\b', ql) and \
       not re.search(r'\b(avg|sum)\s*\(', s): h.add('F4')
    if re.search(r'\b(each|per |for every|respectively|by each)\b', ql) and not hg: h.add('F5')
    if re.search(r'\bboth\b.*\band\b', ql) and 'intersect' not in s and s.count(' and ') < 2: h.add('F6')
    if e and e['ncol'] >= 3 and re.search(r'\b(what is the|who is the|name of the)\b', ql) \
       and not re.search(r'\b(and|,)\b', ql.split('?')[0]): h.add('F7')
    ts = {t for t in re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s) if t in fkg(db)}
    if len(ts) >= 2:
        try:
            if not nx.is_connected(nx.Graph(fkg(db).subgraph(ts))): h.add('F8')
        except Exception: pass
    if e and e['n'] == 0 and re.search(r'^\s*(what are all|list all|show all)\b', ql): h.add('F9')
    return h
SIG, AST, PLAN, HIT = [], [], [], []
for q, r in enumerate(R):
    db = r['db_id']
    SIG.append([(exq(s, db)['sig'] if exq(s, db) else None) for s in SQ[q]])
    AST.append([ast2(s or '', db) for s in SQ[q]])
    PLAN.append([plan_h(s, db) for s in SQ[q]])
    HIT.append([rules(s, r['question'], db) for s in SQ[q]])
OP = np.array([classify_op(r['question']) for r in R])
def grp(q, pool, key=None):
    g = defaultdict(list)
    for i in pool:
        if SIG[q][i] is None: continue
        g[SIG[q][i] if key is None else (SIG[q][i], key(q, i))].append(i)
    return g
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
def topv(q, pool, det=None, lam=0.5):
    g = grp(q, pool)
    if not g: return pool[0]
    if det is None:
        key = lambda s: (len(g[s]), -min(g[s]))
    elif det == 'falsify':
        key = lambda s: (len(g[s]) * (1 - lam * np.mean([1.0 if HIT[q][i] else 0.0 for i in g[s]])),
                         -min(g[s]))
    elif det == 'falsify_excl':
        cand = [s for s in g if not all(HIT[q][i] for i in g[s])] or list(g)
        return stage2(g[max(cand, key=lambda s: (len(g[s]), -min(g[s])))], q)
    elif det == 'multiview':
        a2 = mvtop(q, pool, AST); a3 = mvtop(q, pool, PLAN)
        key = lambda s: (len(g[s]) * {1: 1 - lam, 2: 1.0, 3: 1.0 + lam}[
            1 + int(bool(set(g[s]) & a2)) + int(bool(set(g[s]) & a3))], -min(g[s]))
    elif det == 'ds':
        key = lambda s: (sum(DS[(i, OP[q])] for i in g[s]), -min(g[s]))
    elif det == 'combo':
        a2 = mvtop(q, pool, AST); a3 = mvtop(q, pool, PLAN)
        key = lambda s: (sum(DS[(i, OP[q])] for i in g[s])
                         * (1 - lam * np.mean([1.0 if HIT[q][i] else 0.0 for i in g[s]]))
                         * {1: 1 - lam, 2: 1.0, 3: 1.0 + lam}[
                             1 + int(bool(set(g[s]) & a2)) + int(bool(set(g[s]) & a3))],
                         -min(g[s]))
    return stage2(g[max(g, key=key)], q)
def mvtop(q, pool, V):
    h = defaultdict(list)
    for i in pool:
        if SIG[q][i] is None or V[q][i] is None: continue
        h[V[q][i]].append(i)
    return set(h[max(h, key=lambda s: (len(h[s]), -min(h[s])))]) if h else set()
def ds_fit(pool):
    S = sorted(set(OP.tolist())); a = {(j, s): 0.7 for j in pool for s in S}
    for _ in range(30):
        num = defaultdict(float); den = defaultdict(float)
        for q in range(N):
            g = grp(q, pool)
            if not g: continue
            cs = list(g); K = len(cs); lp = {}
            for c in cs:
                v = 0.0
                for j in pool:
                    vt = next((cc for cc in cs if j in g[cc]), None)
                    if vt is None: continue
                    aj = a[(j, OP[q])]
                    v += np.log(aj if vt == c else max((1 - aj) / max(K - 1, 1), 1e-9))
                lp[c] = v
            m = max(lp.values()); w = {c: np.exp(lp[c] - m) for c in cs}; z = sum(w.values())
            for j in pool:
                vt = next((cc for cc in cs if j in g[cc]), None)
                if vt is None: continue
                num[(j, OP[q])] += w[vt] / z; den[(j, OP[q])] += 1.0
        na = {k: min(max(num[k] / max(den[k], 1e-9), 0.05), 0.99) for k in a}
        if max(abs(na[k] - a[k]) for k in a) < 1e-5: return na
        a = na
    return a
def ev(pool, det=None, lam=0.5):
    return np.array([TS[q][topv(q, pool, det, lam)] for q in range(N)], int)
P8 = list(range(8)); DS = ds_fit(P8)
base = ev(P8)
print(f'基线(8 候选)QM-TS {100*base.mean():.2f}\n')

# ---------- 1. 池变小时,检测的作用面变大了吗 ----------
print('=' * 76); print('1. 池变小 → 检测的作用面变大吗'); print('=' * 76)
print(f'  {"池":22s} {"n":>2s} {"平均簇数":>7s} {"最大簇均":>7s} {"并列率":>6s} '
      f'{"整簇被证伪率":>10s} {"视图分歧率":>9s} {"QM-TS":>7s}')
def surface(pool):
    nc, sz, tie, fals, mvd = [], [], 0, 0, 0
    for q in range(N):
        g = grp(q, pool)
        if not g: continue
        o = sorted(g.values(), key=lambda m: (-len(m), min(m)))
        nc.append(len(g)); sz.append(len(o[0]))
        if len(o) >= 2 and len(o[0]) == len(o[1]): tie += 1
        if all(HIT[q][i] for i in o[0]): fals += 1
        a2 = mvtop(q, pool, AST); a3 = mvtop(q, pool, PLAN)
        if not (set(o[0]) & a2) or not (set(o[0]) & a3): mvd += 1
    return np.mean(nc), np.mean(sz), tie / N, fals / N, mvd / N
POOLS = [('8 候选(现部署)', P8)]
badratio = {}
for i in P8:
    bad = good = 0
    for q in range(N):
        g = grp(q, P8)
        if not g: continue
        t = max(g.values(), key=lambda m: (len(m), -min(m)))
        if i in t: (good if any(TS[q][j] for j in t) else bad).__iadd__ if False else None
        if i in t:
            if any(TS[q][j] for j in t): good += 1
            else: bad += 1
    badratio[i] = bad / max(good, 1)
order = sorted(P8, key=lambda i: -badratio[i])
print(f'  (按"在错误胜出簇/在正确胜出簇"降序:' +
      ', '.join(f'{SH[i]} {badratio[i]:.3f}' for i in order) + ')')
for k in (1, 2, 3):
    POOLS.append((f'去掉最坏 {k} 个({",".join(SH[i] for i in order[:k])})',
                  [i for i in P8 if i not in order[:k]]))
for nm, pool in POOLS:
    a, b, c, d, e = surface(pool)
    v = ev(pool)
    print(f'  {nm:22s} {len(pool):2d} {a:7.2f} {b:7.2f} {100*c:5.1f}% {100*d:9.1f}% '
          f'{100*e:8.1f}% {100*v.mean():7.2f}')

# ---------- 2. 剪枝 × 检测,穷举 ----------
print('\n' + '=' * 76); print('2. 剪枝(穷举 1–3 个)× 检测机制,全量评测'); print('=' * 76)
combos = [()] + [tuple(c) for k in (1, 2, 3) for c in itertools.combinations(P8, k)]
DETS = [(None, 0, '数人头(对照)'), ('falsify', 0.5, '证伪降权 0.5'),
        ('falsify_excl', 0, '整簇被证伪则排除'), ('multiview', 0.3, '多视图门控 0.3'),
        ('ds', 0, 'DS 加权'), ('combo', 0.3, '三者合并')]
best = []
for c in combos:
    pool = [i for i in P8 if i not in c]
    if len(pool) < 4: continue
    DS = ds_fit(pool) if any(d[0] in ('ds', 'combo') for d in DETS) else DS
    for det, lam, dn in DETS:
        v = ev(pool, det, lam)
        best.append((v.mean(), c, dn, v))
best.sort(key=lambda x: -x[0])
print(f'  {"剪枝":22s} {"检测":18s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
for m, c, dn, v in best[:12]:
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    nm = '不剪' if not c else '去 ' + ','.join(SH[i] for i in c)
    print(f'  {nm:22s} {dn:18s} {100*m:7.2f} {100*(m-base.mean()):+6.2f} '
          f'{w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
print(f'  … 共 {len(best)} 种组合,其中优于基线的 {sum(1 for m, _, _, _ in best if m > base.mean())} 种')

# ---------- 3. 逐对话 5 折 CV ----------
print('\n' + '=' * 76); print('3. 逐对话 5 折 CV(剪枝+检测在训练折上选,留出折上评)'); print('=' * 76)
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0); perm = list(uq); rng.shuffle(perm)
folds = [set(perm[i::5]) for i in range(5)]
CACHE = {}
for m, c, dn, v in best: CACHE[(c, dn)] = v
oof = np.zeros(N, int); picks = []
for fo in folds:
    te = np.isin(DID, list(fo)); tr = ~te
    k = max(CACHE, key=lambda k: CACHE[k][tr].mean())
    picks.append(k); oof[te] = CACHE[k][te]
w = int(((oof == 1) & (base == 0)).sum()); l = int(((oof == 0) & (base == 1)).sum())
print(f'  折外 QM-TS {100*oof.mean():.2f}  vs 基线 {100*base.mean():.2f} '
      f'(Δ{100*(oof.mean()-base.mean()):+.2f})  赢{w}/输{l}')
print(f'  五折各自选中:' + ' | '.join(
    ('不剪' if not c else '去' + ','.join(SH[i] for i in c)) + '+' + dn for c, dn in picks))
