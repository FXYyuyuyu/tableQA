#!/usr/bin/env python3
"""用户提的四种簇划分:AST / 骨架指纹 / 连接拓扑图同构 / 生成侧信号。

用户的判据说得很准:"所有有效的簇划分,本质都是构造某种精确等价关系,最大化正确簇内聚度、
最大化错误簇离散度"。这个判据本身给出了一个**先验的不对称**,值得先说清楚:

  正确候选之间必然执行同签名(都对 = 同一个答案)⇒ **正确簇在现关系下内聚度已经是 100%,
  没有可提升空间**。任何新等价关系能做的只有一件事:**把错误簇切开**(提高错误离散度)。

所以决定性的先行测量是:**当前那个"赢了正确簇"的错误簇,其成员在结构上到底一不一样?**
如果它们 AST 逐字相同,任何结构划分都切不动它。(第 12 节的多实例扰动切开了 14.9% 却零判别力,
死因正是"多数候选共享同一误读"。)

四种关系:
  E1 AST 规范形    sqlglot 解析 → 别名解析回表名 → WHERE 合取项排序 → 重新序列化
  E2 骨架指纹      去掉一切标识符与字面量,只留结构关键词序列的哈希
  E3 连接拓扑      节点=表、边=join 等值条件,networkx WL 哈希(带标签=精确拓扑,不带=纯形状)
  E4 生成侧        think 长度分位 / 响应长度分位(DashScope 与 vLLM 均未回传 logprob)
"""
import json, os, re, sys, hashlib
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
import sqlglot
from sqlglot import exp
import networkx as nx
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]


# ---------------- E1 AST 规范形 ----------------
def ast_key(sql):
    try:
        t = sqlglot.parse_one(sql, read='sqlite')
    except Exception:
        return 'PARSE_FAIL:' + re.sub(r'\s+', ' ', (sql or '').strip().lower())
    alias = {}
    for tb in t.find_all(exp.Table):
        if tb.alias: alias[tb.alias.lower()] = tb.name.lower()
    for col in t.find_all(exp.Column):
        tq = col.args.get('table')
        if tq is not None:
            nm = tq.name.lower()
            col.set('table', exp.to_identifier(alias.get(nm, nm)))
    for tb in t.find_all(exp.Table):
        tb.set('alias', None)
    # 合取项排序:WHERE a AND b 与 WHERE b AND a 是同一个逻辑
    for w in list(t.find_all(exp.Where)):
        conj = []
        def flat(n):
            if isinstance(n, exp.And): flat(n.left); flat(n.right)
            else: conj.append(n)
        flat(w.this)
        if len(conj) > 1:
            conj.sort(key=lambda n: n.sql(dialect='sqlite').lower())
            cur = conj[0]
            for n in conj[1:]: cur = exp.And(this=cur, expression=n)
            w.set('this', cur)
    try:
        s = t.sql(dialect='sqlite', normalize=True, comments=False)
    except Exception:
        s = t.sql()
    return re.sub(r'\s+', ' ', s.strip().lower())


# ---------------- E2 骨架指纹 ----------------
KW = (r'\b(select|distinct|from|join|left|inner|on|where|and|or|group|by|having|order|asc|desc|'
      r'limit|union|intersect|except|count|sum|avg|min|max|not|in|like|between|exists|as)\b|[(),*=<>]')
def skel_key(sql):
    t = re.sub(r"'[^']*'", 'V', re.sub(r'\s+', ' ', (sql or '').strip().lower()))
    t = re.sub(r'\b\d+(\.\d+)?\b', 'N', t)
    return hashlib.md5(' '.join(re.findall(KW, t) and
                                [m if isinstance(m, str) else m[0]
                                 for m in re.findall(KW, t)]).encode()).hexdigest()[:12]


# ---------------- E3 连接拓扑 ----------------
def topo_key(sql, labeled=True):
    try:
        t = sqlglot.parse_one(sql, read='sqlite')
    except Exception:
        return 'FAIL'
    alias = {}
    for tb in t.find_all(exp.Table):
        if tb.alias: alias[tb.alias.lower()] = tb.name.lower()
        alias.setdefault(tb.name.lower(), tb.name.lower())
    G = nx.Graph()
    for tb in t.find_all(exp.Table):
        G.add_node(tb.name.lower(), lab=tb.name.lower() if labeled else 'T')
    for eq in t.find_all(exp.EQ):
        l, r = eq.left, eq.right
        if isinstance(l, exp.Column) and isinstance(r, exp.Column):
            lt = alias.get((l.args.get('table').name.lower() if l.args.get('table') else ''), None)
            rt = alias.get((r.args.get('table').name.lower() if r.args.get('table') else ''), None)
            if lt and rt and lt != rt:
                G.add_edge(lt, rt, lab='-'.join(sorted([l.name.lower(), r.name.lower()]))
                           if labeled else 'E')
    if G.number_of_nodes() == 0: return 'EMPTY'
    return nx.weisfeiler_lehman_graph_hash(G, node_attr='lab',
                                           edge_attr='lab' if G.number_of_edges() else None,
                                           iterations=3)


KEYS = {'E1_AST': ast_key, 'E2_骨架': skel_key,
        'E3_拓扑带标签': lambda s: topo_key(s, True),
        'E3_拓扑纯形状': lambda s: topo_key(s, False)}
for r in R:
    for c in r['cands']:
        for k, f in KEYS.items():
            try: c[k] = f(c['sql'] or '')
            except Exception: c[k] = 'ERR'

# ---------------- 先行测量:错误的胜出簇切得开吗 ----------------
print('=== 先行测量:正确簇内聚度 / 错误胜出簇的结构异质性 ===')
coh = defaultdict(list); split = defaultdict(list); nmem = []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    if not g: continue
    top = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    cor = [i for i in range(8) if r['cands'][i]['ts']]
    # 正确簇内聚度:所有正确候选是否落在同一类
    if len(cor) >= 2:
        for k in KEYS: coh[k].append(len({r['cands'][i][k] for i in cor}) == 1)
        coh['执行签名'].append(len({r['cands'][i]['sig'] for i in cor}) == 1)
    # 错误胜出簇:该簇全错,且池中另有正确候选
    if len(top) >= 2 and not any(r['cands'][i]['ts'] for i in top) and cor:
        nmem.append(len(top))
        for k in KEYS: split[k].append(len({r['cands'][i][k] for i in top}))
print(f'  正确候选 ≥2 的轮 {len(coh["执行签名"])};错误胜出簇(全错且池中有正确){len(nmem)} 轮,'
      f'平均 {np.mean(nmem):.2f} 个成员')
print(f'\n  {"关系":14s} {"正确簇内聚度%":>13s} {"错误胜出簇类数":>14s} {"能切开的比例%":>13s}')
print(f'  {"执行签名(现)":14s} {100*np.mean(coh["执行签名"]):13.1f} {1.00:14.2f} {0.0:13.1f}')
for k in KEYS:
    print(f'  {k:14s} {100*np.mean(coh[k]):13.1f} {np.mean(split[k]):14.2f} '
          f'{100*np.mean([x > 1 for x in split[k]]):13.1f}')

# ---------------- 端到端:六种用法 ----------------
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
                     int(bool(re.search(r'\b(as t\d)\b', s)))], float)
def rep(mem, r):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))

def run(mode, key=None):
    out = []
    for r in R:
        g = defaultdict(list)
        for i in range(8):
            c = r['cands'][i]
            if c['sig'] is None: continue
            if mode == 'sig': g[c['sig']].append(i)
            elif mode == 'joint': g[(c['sig'], c[key])].append(i)
            elif mode == 'key': g[c[key]].append(i)
            else: g[c['sig']].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        if mode in ('sig', 'joint', 'key'):
            sc = lambda s: (len(g[s]), -min(g[s]))
        elif mode == 'nderiv':          # 票数按"不同推导路径数"算,不按候选数算
            sc = lambda s: (len({r['cands'][i][key] for i in g[s]}), len(g[s]), -min(g[s]))
        elif mode == 'size_then_nd':    # 规模优先,并列时看推导路径数
            sc = lambda s: (len(g[s]), len({r['cands'][i][key] for i in g[s]}), -min(g[s]))
        mem = g[max(g, key=sc)]
        out.append(r['cands'][rep(mem, r)]['ts'])
    return np.array(out, int)

base = run('sig')
print(f'\n=== 端到端(基线 执行签名 {100*base.mean():.2f})===')
def show(nm, v):
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:34s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
for k in KEYS:
    show(f'{k} 单独作等价关系', run('key', k))
for k in KEYS:
    show(f'执行签名 ∧ {k}(细化)', run('joint', k))
print()
for k in KEYS:
    show(f'★票数=不同推导路径数({k})', run('nderiv', k))
for k in KEYS:
    show(f'规模优先,并列看路径数({k})', run('size_then_nd', k))

# ---------------- E4 生成侧信号 ----------------
print('\n=== E4 生成侧信号(DashScope/vLLM 均未回传 logprob,只能用长度类代理)===')
runs = {'e055_retr_k6': 'e055_retr_k6', 'e054_retrieval': 'e054_retrieval',
        'e056_retr_k8': 'e056_retr_k8', 'e057_retr_embed': 'e057_retr_embed',
        'e020_think_iso_retrieval': 'e020_think_iso_retrieval'}
TR = {}
for nm, run_dir in runs.items():
    p = f'src/runs/{run_dir}/traces.jsonl'
    if not os.path.exists(p): continue
    d = {}
    for l in open(p, encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    TR[nm] = d
have = [n for n in NAMES if n in TR]
print(f'  可取到 think 的候选 {len(have)}/8:{have}')
if have:
    lens = defaultdict(list)
    for r in R:
        k = (r['dialog_id'], r['turn_id'])
        for n in have:
            t = (TR[n].get(k) or {})
            resp = t.get('response', '') or ''
            m = re.search(r'(?s)<think>(.*?)</think>', resp)
            lens[n].append(len(m.group(1)) if m else 0)
    # think 长度作为**簇内**证据:同轮 think 更短的候选是否更可能对
    tot = w = 0
    for qi, r in enumerate(R):
        cand = [(lens[n][qi], NAMES.index(n)) for n in have if lens[n][qi] > 0]
        if len(cand) < 2: continue
        pos = [i for _, i in cand if r['cands'][i]['ts']]; neg = [i for _, i in cand if not r['cands'][i]['ts']]
        L = {i: l for l, i in cand}
        for a in pos:
            for b in neg:
                tot += 1; w += (L[a] < L[b]) + 0.5 * (L[a] == L[b])
    print(f'  think 更短→更可能对,轮内配对 AUC {w/max(tot,1):.3f}(n={tot})')
    q = {}
    for n in have:
        v = np.array(lens[n], float); q[n] = np.digitize(v, np.quantile(v[v > 0], [.25, .5, .75]))
    out = []
    for qi, r in enumerate(R):
        g = defaultdict(list)
        for i in range(8):
            c = r['cands'][i]
            if c['sig'] is None: continue
            nm = NAMES[i]
            g[(c['sig'], int(q[nm][qi]) if nm in q else -1)].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        out.append(r['cands'][rep(mem, r)]['ts'])
    show('执行签名 ∧ think长度分位', np.array(out, int))
