#!/usr/bin/env python3
"""用户提案 4(2):执行信号分层 —— 从「结果一致」升级为「结果 + 执行路径」双维度共识。

现签名只看**结果**。执行路径(SQLite `EXPLAIN QUERY PLAN`:扫哪些表、用不用索引、连接顺序)
是一个此前完全没进过签名的维度,而且它不是 SQL 文本的表面变换 —— 它是查询优化器对**语义**
的解读,别名/条件顺序/写法差异会被优化器归一掉。

两种相反的用法都测,因为先验方向不明:
  (a) **细化**:签名 =(结果, 执行路径)。同结果但不同路径 = 不同推导 ⇒ 拆开投票
  (b) **加权**:一个簇的证据强度按其**不同执行路径数**算,而不是按候选数算
      —— 直接打击"检索四人组生成同一条查询投出四票"的虚假多数
外加 (c) 只用路径本身聚类,和 (d) 路径作簇内代表的打破平局依据。
"""
import json, os, re, sys, sqlite3, hashlib
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
_P = {}


def plan_of(sql, db):
    """EXPLAIN QUERY PLAN 的规范化指纹:去掉行数估计等噪声,保留扫表/索引/连接结构。"""
    k = (db, sql)
    if k in _P: return _P[k]
    if not sql: _P[k] = None; return None
    p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    try:
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
        con.text_factory = lambda b: b.decode('utf-8', 'ignore')
        rows = con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()
        con.close()
    except Exception:
        _P[k] = None; return None
    steps = []
    for r_ in rows:
        d = str(r_[-1]).lower()
        d = re.sub(r'\(~\d+ rows?\)', '', d)          # 行数估计:噪声
        d = re.sub(r'\bas \w+\b', '', d)               # 别名
        d = re.sub(r'\s+', ' ', d).strip()
        steps.append(d)
    _P[k] = hashlib.md5(' | '.join(steps).encode()).hexdigest()[:12] if steps else 'EMPTY'
    return _P[k]


for r in R:
    for c in r['cands']:
        c['path'] = plan_of(c['sql'], r['db_id'])

# ---------------- 先行测量 ----------------
print('=== 先行测量:执行路径在簇内切得开吗 ===')
tot = multi = 0
coh_ok, split_bad = [], []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    if not g: continue
    for s, mem in g.items():
        if len(mem) < 2: continue
        tot += 1
        k = len({r['cands'][i]['path'] for i in mem})
        multi += (k > 1)
    cor = [i for i in range(8) if r['cands'][i]['ts']]
    if len(cor) >= 2:
        coh_ok.append(len({r['cands'][i]['path'] for i in cor}) == 1)
    top = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(top) >= 2 and not any(r['cands'][i]['ts'] for i in top) and cor:
        split_bad.append(len({r['cands'][i]['path'] for i in top}))
print(f'  多成员簇 {tot} 个,其中执行路径不唯一的 {multi} ({100*multi/max(tot,1):.1f}%)')
print(f'  正确簇内聚度(所有正确候选同路径){100*np.mean(coh_ok):.1f}%'
      f'   [对照:执行签名 94.1%,AST v2 67.2%]')
print(f'  错误胜出簇平均路径数 {np.mean(split_bad):.2f},能切开 {100*np.mean([x>1 for x in split_bad]):.1f}%'
      f'   [对照:AST 40.2%,拓扑 8.2%]')

# ---------------- 端到端 ----------------
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}
def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db); _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def rep(mem, r, by_path=False):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    if by_path and len(lv) > 1:                       # (d) 路径多数票再打破平局
        pc = Counter(r['cands'][i]['path'] for i in lv if r['cands'][i]['path'])
        if pc:
            tp = max(pc.items(), key=lambda kv: kv[1])[0]
            l2 = [i for i in lv if r['cands'][i]['path'] == tp]
            if l2: lv = l2
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def run(mode):
    out = []
    for r in R:
        g = defaultdict(list)
        for i in range(8):
            c = r['cands'][i]
            if c['sig'] is None: continue
            key = c['sig'] if mode in ('base', 'npath', 'reptie') else \
                  ((c['sig'], c['path']) if mode == 'refine' else c['path'])
            g[key].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        if mode == 'npath':      # (b) 证据强度 = 不同执行路径数
            sc = lambda s: (len({r['cands'][i]['path'] for i in g[s]}), len(g[s]), -min(g[s]))
        else:
            sc = lambda s: (len(g[s]), -min(g[s]))
        mem = g[max(g, key=sc)]
        out.append(r['cands'][rep(mem, r, by_path=(mode == 'reptie'))]['ts'])
    return np.array(out, int)


base = run('base')
print(f'\n=== 端到端(基线 {100*base.mean():.2f})===')
for mode, nm in (('refine', '(a) 签名 =(结果, 执行路径)细化'),
                 ('npath', '(b) 簇证据强度 = 不同执行路径数'),
                 ('path', '(c) 只用执行路径聚类'),
                 ('reptie', '(d) 路径多数票作簇内打破平局')):
    v = run(mode)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:34s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')

# ---------------- 路径能否识别"虚假多数" ----------------
print('\n=== 路径能否识别"虚假多数"(胜出簇正确 vs 全错)===')
py, pn = [], []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    if not g: continue
    top = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(top) < 2: continue
    k = len({r['cands'][i]['path'] for i in top}) / len(top)   # 路径多样性
    (py if any(r['cands'][i]['ts'] for i in top) else pn).append(k)
print(f'  胜出簇含正确({len(py)}):路径多样性 {np.mean(py):.3f}')
print(f'  胜出簇全错  ({len(pn)}):路径多样性 {np.mean(pn):.3f}')
auc = sum((a > b) + 0.5*(a == b) for a in py for b in pn) / max(len(py)*len(pn), 1)
print(f'  "路径越多样 → 越可能正确" AUC {auc:.3f}(0.5=零信息)')

# ---------------- 反向:路径越单一越可能正确 ----------------
print('\n=== 反向用法(路径多样性低 → 正确)===')
def run2(mode):
    out = []
    for r in R:
        g = defaultdict(list)
        for i in range(8):
            if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        def npath(s): return len({r['cands'][i]['path'] for i in g[s]})
        def ratio(s): return npath(s) / len(g[s])
        if mode == 'few':        sc = lambda s: (-npath(s), len(g[s]), -min(g[s]))
        elif mode == 'size_few': sc = lambda s: (len(g[s]), -npath(s), -min(g[s]))
        elif mode == 'ratio':    sc = lambda s: (-ratio(s), len(g[s]), -min(g[s]))
        elif mode == 'size_ratio': sc = lambda s: (len(g[s]), -ratio(s), -min(g[s]))
        elif mode == 'pen':      sc = lambda s: (len(g[s]) - 2.0 * (npath(s) - 1), -min(g[s]))
        mem = g[max(g, key=sc)]
        out.append(r['cands'][rep(mem, r)]['ts'])
    return np.array(out, int)
for mode, nm in (('few', '路径数少者优先(规模次之)'), ('size_few', '规模优先,并列看路径数少'),
                 ('ratio', '路径多样性低者优先'), ('size_ratio', '规模优先,并列看多样性低'),
                 ('pen', '规模 − 2×(路径数−1)')):
    v = run2(mode)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:30s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')

# ---------------- 控制簇大小 ----------------
print('\n=== 控制簇大小后,路径多样性还有信号吗 ===')
rows = []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    if len(g) < 2: continue
    for s, mem in g.items():
        rows.append(dict(q=id(r), size=len(mem),
                         np=len({r['cands'][i]['path'] for i in mem}),
                         ratio=len({r['cands'][i]['path'] for i in mem}) / len(mem),
                         y=any(r['cands'][i]['ts'] for i in mem)))
byq = defaultdict(list)
for i, f in enumerate(rows): byq[f['q']].append(i)
pairs = [(a, b) for q in byq for a in byq[q] for b in byq[q] if rows[a]['y'] and not rows[b]['y']]
eq = [(a, b) for a, b in pairs if rows[a]['size'] == rows[b]['size']]
def auc_on(key, ps, sign=-1):
    if not ps: return float('nan')
    return sum((sign*rows[a][key] > sign*rows[b][key]) + 0.5*(rows[a][key] == rows[b][key])
               for a, b in ps) / len(ps)
print(f'  全部簇对 {len(pairs)},同规模簇对 {len(eq)}')
for key in ('np', 'ratio', 'size'):
    sg = 1 if key == 'size' else -1
    print(f'  {key:6s}(方向:{"大" if sg>0 else "小"}者为正)  全部 {auc_on(key, pairs, sg):.3f}   '
          f'同规模 {auc_on(key, eq, sg):.3f}')
