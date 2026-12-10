#!/usr/bin/env python3
"""Q2(用户的重要修正):重要的不是"正确簇的内聚度",而是**尽可能把正确候选归进那个会被选中的
大簇** —— 即最大化"被选中簇的含正确率(containment)"。

这是一个和之前完全不同的优化方向。之前所有尝试都在**细化**关系(AST/骨架/拓扑,把簇切碎),
而这个目标要求**粗化**:关系越粗,簇越大,被选中的大簇越可能**含有**正确候选;代价是簇内要
自己把正确的那个挑出来,失败从"簇间"搬到"簇内"。

现状分账(第 24 节):簇间失手 21.70pp,簇内失手 3.16pp —— 簇内错得少得多。
如果粗化能把簇间损失搬进簇内,而簇内规则又比簇间规则强,就是净赚。这是可测的。

从细到粗一族关系,每档报三个数:
  containment  被选中簇含 ≥1 个 TS 正确候选的比例(两阶段法的天花板)
  realized     沿用当前簇内规则(列名多数票 → 形式规则)后的实际 QM-TS
  簇内损失      containment − realized
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
_E = {}


def facts(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(rows=tuple(sorted(e.rows)), rset=tuple(sorted(set(e.rows))),
                 cols=tuple(c.lower() for c in e.columns), n_cols=len(e.columns),
                 n_rows=e.n_rows,
                 col0=tuple(sorted({r[0] for r in e.rows})) if e.rows and e.columns else ())
    return _E[k]


def tabs(s):
    return tuple(sorted(set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)',
                                       re.sub(r'\s+', ' ', (s or '').lower())))))


REL = {
    '1 (行多重集, 列数) 现规则': lambda f, s: (f['rows'], f['n_cols']),
    '2 (行集合去重, 列数)':      lambda f, s: (f['rset'], f['n_cols']),
    '3 行集合(忽略列数)':        lambda f, s: (f['rset'],),
    '4 首列取值集合':            lambda f, s: (f['col0'],),
    '5 列名':                   lambda f, s: (f['cols'],),
    '6 结果形状(行数,列数)':      lambda f, s: (f['n_rows'], f['n_cols']),
    '7 表集合':                 lambda f, s: tabs(s),
    '8 全部并为一簇(无执行聚类)':  lambda f, s: ('ALL',),
}

SIGN = np.array([-1, 1, 1, -1, -1, 1], float)


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def rep(mem, r):
    """当前簇内规则:列名多数票 → 形式规则打破平局。"""
    if len(mem) < 2: return min(mem)
    db = r['db_id']
    C = {i: (facts(r['cands'][i]['sql'], db) or {}).get('cols') for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else:
        lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


print(f'{"等价关系":26s} {"平均簇数":>8s} {"最大簇均":>8s} {"containment":>12s} {"realized":>9s} {"簇内损失":>8s}')
res = {}
for nm, f in REL.items():
    cont = []; real = []; ncl = []; sz = []
    for r in R:
        g = defaultdict(list)
        for i in range(8):
            fa = facts(r['cands'][i]['sql'], r['db_id'])
            if fa is None or fa['n_rows'] == 0: continue      # 与现规则一致:空/错不参与
            g[f(fa, r['cands'][i]['sql'])].append(i)
        if not g:
            cont.append(r['cands'][0]['ts']); real.append(r['cands'][0]['ts'])
            ncl.append(0); sz.append(0); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        ncl.append(len(g)); sz.append(len(mem))
        cont.append(any(r['cands'][i]['ts'] for i in mem))
        real.append(r['cands'][rep(mem, r)]['ts'])
    cont = np.array(cont, int); real = np.array(real, int)
    res[nm] = (cont, real)
    print(f'{nm:26s} {np.mean(ncl):8.2f} {np.mean(sz):8.2f} {100*cont.mean():12.2f} '
          f'{100*real.mean():9.2f} {100*(cont.mean()-real.mean()):8.2f}')

b = res['1 (行多重集, 列数) 现规则'][1]
print(f'\n{"":26s} {"vs 现规则":>10s}')
for nm, (c, v) in res.items():
    w = int(((v == 1) & (b == 0)).sum()); l = int(((v == 0) & (b == 1)).sum())
    print(f'{nm:26s} {100*(v.mean()-b.mean()):+10.2f}  赢{w:3d}/输{l:3d} '
          f'χ²={(w-l)**2/max(w+l,1):5.2f}{" SIG" if (w-l)**2/max(w+l,1) > 3.84 else ""}')
print(f'\n对照:池 oracle(任一候选对){100*np.mean([any(c["ts"] for c in r["cands"]) for r in R]):.2f}')

# ---------------- 分层:粗关系定簇 → 簇内用执行签名细分 → 列名多数票 ----------------
print('\n=== 分层两级(粗关系选大簇 → 簇内按执行签名再选大簇 → 列名多数票+形式)===')
print(f'{"一级关系":26s} {"containment":>12s} {"realized":>9s} {"vs 现规则":>9s}')
for nm, f in REL.items():
    real = []; cont = []
    for r in R:
        g = defaultdict(list)
        for i in range(8):
            fa = facts(r['cands'][i]['sql'], r['db_id'])
            if fa is None or fa['n_rows'] == 0: continue
            g[f(fa, r['cands'][i]['sql'])].append(i)
        if not g:
            real.append(r['cands'][0]['ts']); cont.append(r['cands'][0]['ts']); continue
        L1 = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        cont.append(any(r['cands'][i]['ts'] for i in L1))
        h = defaultdict(list)
        for i in L1:
            fa = facts(r['cands'][i]['sql'], r['db_id'])
            h[(fa['rows'], fa['n_cols'])].append(i)
        L2 = h[max(h, key=lambda s: (len(h[s]), -min(h[s])))]
        real.append(r['cands'][rep(L2, r)]['ts'])
    real = np.array(real, int); cont = np.array(cont, int)
    w = int(((real == 1) & (b == 0)).sum()); l = int(((real == 0) & (b == 1)).sum())
    print(f'{nm:26s} {100*cont.mean():12.2f} {100*real.mean():9.2f} '
          f'{100*(real.mean()-b.mean()):+9.2f}  赢{w:3d}/输{l:3d} '
          f'χ²={(w-l)**2/max(w+l,1):5.2f}{" SIG" if (w-l)**2/max(w+l,1) > 3.84 else ""}')

# ---------------- 天花板:粗关系 + 完美簇内选择 ----------------
print('\n=== 上界:若簇内选择完美(oracle),各关系能到多少 ===')
for nm, f in REL.items():
    cont = []
    for r in R:
        g = defaultdict(list)
        for i in range(8):
            fa = facts(r['cands'][i]['sql'], r['db_id'])
            if fa is None or fa['n_rows'] == 0: continue
            g[f(fa, r['cands'][i]['sql'])].append(i)
        if not g: cont.append(r['cands'][0]['ts']); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        cont.append(any(r['cands'][i]['ts'] for i in mem))
    print(f'  {nm:26s} {100*np.mean(cont):6.2f}')
print(f'  {"池 oracle(上界的上界)":26s} '
      f'{100*np.mean([any(c["ts"] for c in r["cands"]) for r in R]):6.2f}')
