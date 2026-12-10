#!/usr/bin/env python3
"""提案 1:并列场景的外部维度仲裁。

用户的推理是对的,值得单独验:**并列时票数信息为零(等于抛硬币),所以即使一个全局 AUC 只有
0.55 的弱信号,在这个子集上也可能强过默认排序**。此前第 26/33/34/37 节测的都是**全局**用法,
从未在并列子集上单独评估过。

先算天花板,再测三个仲裁维度:
  D1 连接拓扑合理性:join 是否走 schema 外键最短路径、有无绕路/冗余表
  D2 AST 结构规范性:嵌套深度、子查询数、SQL 长度(越简洁越好)
  D3 执行计划复杂度:EXPLAIN QUERY PLAN 的扫描步数、是否走索引(SEARCH vs SCAN)
"""
import json, os, re, sys, sqlite3, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
import networkx as nx
from t2sql import executor
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
NT = {4, 5}
_E = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(rows=tuple(sorted(e.rows)), ncol=len(e.columns),
                 cols=tuple(c.lower() for c in e.columns))
    return _E[k]
def sig(i, r):
    e = ex(r['cands'][i]['sql'], r['db_id'])
    if e is None: return None
    return (e['rows'], e['ncol']) if e['rows'] else ((), e['cols'])
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, r):
    if len(mem) < 2: return min(mem)
    cc = Counter(ex(r['cands'][i]['sql'], r['db_id'])['cols'] for i in mem
                 if ex(r['cands'][i]['sql'], r['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if ex(r['cands'][i]['sql'], r['db_id'])
               and ex(r['cands'][i]['sql'], r['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
G, ORD = [], []
for r in R:
    g = defaultdict(list)
    for i in range(8):
        s = sig(i, r)
        if s is not None: g[s].append(i)
    G.append(g)
    ORD.append([g[s] for s in sorted(g, key=lambda s: (-len(g[s]), min(g[s])))])
base = np.array([R[q]['cands'][stage2(ORD[q][0], R[q])]['ts'] if ORD[q]
                 else R[q]['cands'][0]['ts'] for q in range(len(R))], int)
print(f'基线 QM-TS {100*base.mean():.2f}')

# ---------------- 触发集与天花板 ----------------
def trig_sets():
    T = {}
    T['A 前两簇并列且都=2'] = [q for q in range(len(R)) if len(ORD[q]) >= 2
                          and len(ORD[q][0]) == len(ORD[q][1]) == 2]
    T['B 前两簇完全并列(任意规模)'] = [q for q in range(len(R)) if len(ORD[q]) >= 2
                             and len(ORD[q][0]) == len(ORD[q][1])]
    T['C 最大簇规模 ≤2'] = [q for q in range(len(R)) if ORD[q] and len(ORD[q][0]) <= 2]
    T['D 最大簇无 no-think'] = [q for q in range(len(R)) if ORD[q] and not (set(ORD[q][0]) & NT)]
    T['E 前两簇规模差 ≤1'] = [q for q in range(len(R)) if len(ORD[q]) >= 2
                        and len(ORD[q][0]) - len(ORD[q][1]) <= 1]
    T['★ 低置信度并集(C∪D∪E)'] = sorted(set(T['C 最大簇规模 ≤2']) | set(T['D 最大簇无 no-think'])
                                  | set(T['E 前两簇规模差 ≤1']))
    return T
T = trig_sets()
print(f'\n=== 触发集与天花板 ===')
print(f'  {"场景":26s} {"轮数":>5s} {"基线正确率":>9s} {"池中有正确":>9s} '
      f'{"正确在前两簇内":>12s} {"完美仲裁上限":>11s}')
for nm, idx in T.items():
    if not idx: continue
    b = base[idx].mean()
    inp = np.mean([any(c['ts'] for c in R[q]['cands']) for q in idx])
    in2 = np.mean([any(R[q]['cands'][i]['ts'] for m in ORD[q][:2] for i in m) for q in idx])
    # 完美仲裁 = 前两簇里若有正确簇就选它(簇内仍用现规则)
    per = []
    for q in idx:
        good = [m for m in ORD[q][:2] if any(R[q]['cands'][i]['ts'] for i in m)]
        per.append(R[q]['cands'][stage2(good[0], R[q])]['ts'] if good
                   else R[q]['cands'][stage2(ORD[q][0], R[q])]['ts'])
    gain = (np.mean(per) - b) * len(idx) / len(R)
    print(f'  {nm:26s} {len(idx):5d} {100*b:9.2f} {100*inp:9.2f} {100*in2:12.2f} '
          f'{100*gain:+10.2f}pp')

# ---------------- 三个仲裁维度 ----------------
def fkgraph(db):
    g = nx.Graph()
    sch = SCH[db]
    for t in sch['tab_cols']: g.add_node(t)
    for (t1, c1), (t2, c2) in sch['fk']:
        g.add_edge(t1, t2)
    return g
_FK = {}
def d1_topology(sql, db):
    """连接拓扑合理性:所用表在 FK 图上是否连通且无冗余(越小越好)。"""
    if db not in _FK: _FK[db] = fkgraph(db)
    g = _FK[db]
    ts = set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)',
                        re.sub(r'\s+', ' ', (sql or '').lower())))
    ts = {t for t in ts if t in g}
    if len(ts) <= 1: return 0.0
    try:
        sub = nx.Graph(g.subgraph(ts))
        if not nx.is_connected(sub): return 10.0            # 不连通 = 绕路/缺边
        st = nx.minimum_spanning_tree(sub)
        return float(sub.number_of_edges() - st.number_of_edges())   # 冗余边数
    except Exception:
        return 5.0
def d2_ast(sql):
    s = re.sub(r'\s+', ' ', (sql or '').lower())
    return float(2 * max(0, s.count('select') - 1) + s.count('(') * 0.2 + len(s) / 400.0)
_P = {}
def d3_plan(sql, db):
    k = (db, sql)
    if k in _P: return _P[k]
    p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    try:
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
        rows = con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall(); con.close()
    except Exception:
        _P[k] = 99.0; return 99.0
    n_scan = sum(1 for r_ in rows if 'SCAN' in str(r_[-1]).upper())
    n_srch = sum(1 for r_ in rows if 'SEARCH' in str(r_[-1]).upper())
    _P[k] = float(len(rows) + n_scan - 0.5 * n_srch)
    return _P[k]
def score(mem, r, dims):
    s = 0.0
    for i in mem:
        sq = r['cands'][i]['sql']
        if 'd1' in dims: s += d1_topology(sq, r['db_id'])
        if 'd2' in dims: s += d2_ast(sq)
        if 'd3' in dims: s += d3_plan(sq, r['db_id'])
    return s / max(len(mem), 1)      # 越小越好

print(f'\n=== 三个仲裁维度在并列子集上的判别力(轮内簇对 AUC,越小越好方向已翻转)===')
for nm, idx in (('A 并列且都=2', T['A 前两簇并列且都=2']), ('B 完全并列', T['B 前两簇完全并列(任意规模)'])):
    pairs = []
    for q in idx:
        m1, m2 = ORD[q][0], ORD[q][1]
        y1 = any(R[q]['cands'][i]['ts'] for i in m1); y2 = any(R[q]['cands'][i]['ts'] for i in m2)
        if y1 != y2: pairs.append((q, m1 if y1 else m2, m2 if y1 else m1))
    print(f'  {nm}({len(idx)} 轮,可判别配对 {len(pairs)}):')
    for dims, dn in ((('d1',), 'D1 连接拓扑'), (('d2',), 'D2 AST 简洁'),
                     (('d3',), 'D3 执行计划'), (('d1', 'd2', 'd3'), 'D1+D2+D3 综合')):
        if not pairs: continue
        a = sum((score(g_, R[q], dims) < score(b_, R[q], dims)) +
                0.5 * (score(g_, R[q], dims) == score(b_, R[q], dims))
                for q, g_, b_ in pairs) / len(pairs)
        print(f'    {dn:16s} AUC {a:.3f}')

print(f'\n=== 端到端:并列时用综合分仲裁 ===')
for nm, idx, dims, dn in [('A 并列且都=2', T['A 前两簇并列且都=2'], ('d1', 'd2', 'd3'), '综合'),
                          ('A 并列且都=2', T['A 前两簇并列且都=2'], ('d1',), 'D1'),
                          ('A 并列且都=2', T['A 前两簇并列且都=2'], ('d2',), 'D2'),
                          ('A 并列且都=2', T['A 前两簇并列且都=2'], ('d3',), 'D3'),
                          ('B 完全并列', T['B 前两簇完全并列(任意规模)'], ('d1', 'd2', 'd3'), '综合'),
                          ('B 完全并列', T['B 前两簇完全并列(任意规模)'], ('d2',), 'D2')]:
    S = set(idx)
    out = []
    for q in range(len(R)):
        if q in S and len(ORD[q]) >= 2:
            cands = [m for m in ORD[q] if len(m) == len(ORD[q][0])]
            best = min(cands, key=lambda m: (score(m, R[q], dims), min(m)))
            out.append(R[q]['cands'][stage2(best, R[q])]['ts'])
        else:
            out.append(base[q])
    out = np.array(out, int)
    w = int(((out == 1) & (base == 0)).sum()); l = int(((out == 0) & (base == 1)).sum())
    print(f'  {nm:14s} × {dn:4s}  QM-TS {100*out.mean():6.2f} '
          f'(Δ{100*(out.mean()-base.mean()):+5.2f})  赢{w:3d}/输{l:3d} '
          f'χ²={(w-l)**2/max(w+l,1):5.2f}')
json.dump({k: v for k, v in T.items()},
          open('src/experiments/e081_contrastive/_triggers.json', 'w'))
print('\n触发集已存 _triggers.json(供提案 2/3 的定向生成使用)')
