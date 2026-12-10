#!/usr/bin/env python3
"""两阶段选择:先把簇间规则设计好(允许簇内有损失),再谈簇内。

用户的方法论修正是对的:第 31 节那种"粗化以抬 containment"是本末倒置 —— 粗化不区分对错,
只是把所有人塞进一个大簇。分簇的依据必须是**正确候选与错误候选之间的实际差别**。

那个差别是什么?第 14 节(Q4)测过一个从没被当作**划分依据**用过的量:
    轮内两两归一化编辑距离  (对,对) 0.071 / (错,错) 0.274 / (对,错) 0.425
    **仅同执行簇内**        (对,对) 0.064 / (错,错) 0.129 / (对,错) 0.470
⇒ **正确候选在 SQL 空间里抱得很紧;共享同一执行签名的错误候选却松散一倍。**
这正是"正确 SQL 对应唯一合理逻辑结构"的可测形式:对的只有一种写法附近的小邻域,
错的各错各的、只是碰巧在 dev 库上撞出同一个结果。

第 28 节测过的"执行签名 ∧ AST"是这个思想的**极端版**(距离阈值 = 0),它把正确簇也切碎了。
本脚本测**带阈值**的版本:在执行簇内做单链凝聚,阈值 τ —— 正确簇(0.064)整体存活,
错误簇(0.129+)被切开。外加密度型(DBSCAN 式)与几种簇打分函数。

先验条件先验证:若在 AST v2 规范形上的距离不呈现这个不对称,设计不成立,直接停。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
import sqlglot
from sqlglot import exp
from t2sql import executor
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
sys.path.insert(0, 'src/experiments/e081_contrastive')
from ast_v2 import ast2  # noqa  规范形 v2:别名/列限定/连接位置/表序/等值序/COUNT 归一

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
for r in R:
    for c in r['cands']:
        c['can'] = ast2(c['sql'] or '', r['db_id'])


def toks(s): return re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|\d+|\S", s or '')


def dist(a, b):
    a, b = toks(a), toks(b)
    if not a and not b: return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b), 1)


D = []
for r in R:
    n = 8
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = dist(r['cands'][i]['can'], r['cands'][j]['can'])
    D.append(m)

# ---------------- 先验条件 ----------------
print('=== 先验条件:AST v2 规范形上的距离不对称 ===')
cc, ee, ce = [], [], []
cc_s, ee_s = [], []
for r, m in zip(R, D):
    for i in range(8):
        for j in range(i + 1, 8):
            a, b = r['cands'][i], r['cands'][j]
            if a['sig'] is None or b['sig'] is None: continue
            same = a['sig'] == b['sig']
            if a['ts'] and b['ts']:
                cc.append(m[i, j]); cc_s.append(m[i, j]) if same else None
            elif not a['ts'] and not b['ts']:
                ee.append(m[i, j]); ee_s.append(m[i, j]) if same else None
            else:
                ce.append(m[i, j])
print(f'  全部配对   (对,对) {np.mean(cc):.3f}  (错,错) {np.mean(ee):.3f}  (对,错) {np.mean(ce):.3f}')
print(f'  仅同执行簇 (对,对) {np.mean(cc_s):.3f}  (错,错) {np.mean(ee_s):.3f}  '
      f'比值 {np.mean(ee_s)/max(np.mean(cc_s),1e-9):.2f}×')
print(f'  n: 对对 {len(cc)} / 错错 {len(ee)} / 对错 {len(ce)};同簇 对对 {len(cc_s)} / 错错 {len(ee_s)}')
if np.mean(ee_s) <= np.mean(cc_s):
    print('  !! 先验条件不成立,设计停止'); sys.exit(0)
print('  ⇒ 先验条件成立,继续。')

# ---------------- 第一阶段:分簇 + 簇打分 ----------------
def link(mem, m, tau):
    """单链凝聚:距离 ≤ tau 的候选连通。"""
    parent = {i: i for i in mem}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a in mem:
        for b in mem:
            if a < b and m[a, b] <= tau: parent[find(a)] = find(b)
    out = defaultdict(list)
    for i in mem: out[find(i)].append(i)
    return list(out.values())


def diam(mem, m):
    return max((m[a, b] for a, b in itertools.combinations(mem, 2)), default=0.0)


def stage1(r, m, tau, score, lam=1.0):
    """返回被选中的簇(候选下标列表)。tau=None 表示不细分,直接用执行签名簇。"""
    g = defaultdict(list)
    for i in range(8):
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: return [0]
    cls = []
    for s, mem in g.items():
        cls += ([mem] if tau is None else link(mem, m, tau))
    if score == 'size':
        key = lambda c: (len(c), -min(c))
    elif score == 'size_diam':
        key = lambda c: (len(c), -diam(c, m), -min(c))
    elif score == 'pen':
        key = lambda c: (len(c) - lam * diam(c, m), -min(c))
    elif score == 'dens':      # 密度:成员数 × 平均紧致度
        key = lambda c: (len(c) * (1 - (np.mean([m[a, b] for a, b in
                                                 itertools.combinations(c, 2)]) if len(c) > 1 else 0)),
                         -min(c))
    return max(cls, key=key)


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
def stage2(mem, r):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def ev(tau, score, lam=1.0):
    cont, real = [], []
    for r, m in zip(R, D):
        mem = stage1(r, m, tau, score, lam)
        cont.append(any(r['cands'][i]['ts'] for i in mem))
        real.append(r['cands'][stage2(mem, r)]['ts'])
    return np.array(cont, int), np.array(real, int)


bc, br = ev(None, 'size')
print(f'\n基线(执行签名 + 最大簇 + 列名多数票):containment {100*bc.mean():.2f}  '
      f'realized {100*br.mean():.2f}')
print(f'\n{"第一阶段设计":34s} {"containment":>12s} {"realized":>9s} {"Δreal":>7s} {"簇内损失":>8s}')
best = []
for score in ('size', 'size_diam', 'dens'):
    for tau in (None, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30):
        c, v = ev(tau, score)
        nm = f'{score} τ={tau if tau is not None else "-"}'
        best.append((v.mean(), nm, c, v))
        print(f'  {nm:32s} {100*c.mean():12.2f} {100*v.mean():9.2f} '
              f'{100*(v.mean()-br.mean()):+7.2f} {100*(c.mean()-v.mean()):8.2f}')
for lam in (0.5, 1.0, 2.0):
    for tau in (None, 0.10, 0.20):
        c, v = ev(tau, 'pen', lam)
        nm = f'pen λ={lam} τ={tau if tau is not None else "-"}'
        best.append((v.mean(), nm, c, v))
        print(f'  {nm:32s} {100*c.mean():12.2f} {100*v.mean():9.2f} '
              f'{100*(v.mean()-br.mean()):+7.2f} {100*(c.mean()-v.mean()):8.2f}')
best.sort(reverse=True)
print(f'\n最好的三个:' + ' | '.join(f'{n} {100*m:.2f}' for m, n, _, _ in best[:3]))
mm, nm, c, v = best[0]
w = int(((v == 1) & (br == 0)).sum()); l = int(((v == 0) & (br == 1)).sum())
print(f'  {nm}:赢{w}/输{l} χ²={(w-l)**2/max(w+l,1):.2f}'
      f'{" SIG" if (w-l)**2/max(w+l,1) > 3.84 else "  不显著"}  '
      f'(注意:这是 {len(best)} 个配置里挑出来的)')

# ---------------- 上界:第一阶段完美时,第二阶段能收多少 ----------------
print('\n=== 上界诊断:第一阶段 oracle(总选中含正确候选的簇)+ 现第二阶段 ===')
def ceil_of(tau, score='size'):
    cont, real, orc = [], [], []
    for r, m in zip(R, D):
        g = defaultdict(list)
        for i in range(8):
            if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
        if not g:
            cont.append(0); real.append(r['cands'][0]['ts']); orc.append(0); continue
        cls = []
        for s, mem in g.items(): cls += ([mem] if tau is None else link(mem, m, tau))
        good = [c for c in cls if any(r['cands'][i]['ts'] for i in c)]
        orc.append(bool(good))
        pick = max(good, key=len) if good else max(cls, key=len)
        real.append(r['cands'][stage2(pick, r)]['ts'])
    return np.mean(orc), np.mean(real)
for tau in (None, 0.05, 0.10, 0.20):
    o, v = ceil_of(tau)
    print(f'  τ={str(tau):5s}  第一阶段 oracle 上限 {100*o:6.2f}  '
          f'+ 现第二阶段 → {100*v:6.2f}  (第二阶段损失 {100*(o-v):5.2f})')
print(f'  ⇒ 即使簇间完全解决,现第二阶段也只能兑现到上表 realized 一列;'
      f'\n    剩下的差额就是"正确候选在被选中的簇里却选不出来"。')

# ---------------- 门控式非对称细化:只切"松散反常"的胜出簇 ----------------
print('\n=== 门控细化:仅当胜出簇直径 > θ 时才切开重选(不动紧致的胜出簇)===')
print(f'  {"θ":>6s} {"触发轮":>6s} {"containment":>12s} {"realized":>9s} {"Δ":>7s} {"赢/输":>9s}')
for th in (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30):
    cont, real, fired = [], [], 0
    for r, m in zip(R, D):
        g = defaultdict(list)
        for i in range(8):
            if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
        if not g:
            cont.append(0); real.append(r['cands'][0]['ts']); continue
        cls = [mem for mem in g.values()]
        top = max(cls, key=lambda c: (len(c), -min(c)))
        if len(top) > 1 and diam(top, m) > th:
            fired += 1
            cls = [c for c in cls if c is not top] + link(top, m, th)
            top = max(cls, key=lambda c: (len(c), -min(c)))
        cont.append(any(r['cands'][i]['ts'] for i in top))
        real.append(r['cands'][stage2(top, r)]['ts'])
    cont = np.array(cont, int); real = np.array(real, int)
    w = int(((real == 1) & (br == 0)).sum()); l = int(((real == 0) & (br == 1)).sum())
    print(f'  {th:6.2f} {fired:6d} {100*cont.mean():12.2f} {100*real.mean():9.2f} '
          f'{100*(real.mean()-br.mean()):+7.2f} {w:4d}/{l:<4d}')

# ---------------- 胜出簇直径:对错两组的分布 ----------------
print('\n=== 胜出簇直径的判别力(它是门控的信号源)===')
dv, dy = [], []
for r, m in zip(R, D):
    g = defaultdict(list)
    for i in range(8):
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: continue
    top = max(g.values(), key=lambda c: (len(c), -min(c)))
    if len(top) < 2: continue
    (dy if any(r['cands'][i]['ts'] for i in top) else dv).append(diam(top, m))
print(f'  胜出簇含正确({len(dy)} 轮)直径均值 {np.mean(dy):.3f} 中位 {np.median(dy):.3f}')
print(f'  胜出簇全错  ({len(dv)} 轮)直径均值 {np.mean(dv):.3f} 中位 {np.median(dv):.3f}')
allp = [(a, 1) for a in dy] + [(b, 0) for b in dv]
pos = [a for a, y in allp if y]; neg = [a for a, y in allp if not y]
auc = sum((a < b) + 0.5 * (a == b) for a in pos for b in neg) / max(len(pos) * len(neg), 1)
print(f'  "直径更小 → 胜出簇正确" AUC {auc:.3f}(0.5=零信息)')
