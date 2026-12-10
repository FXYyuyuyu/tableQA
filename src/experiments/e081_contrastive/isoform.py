#!/usr/bin/env python3
"""用户追问:"对错同形"指的是执行结果还是 AST 结构?以及改变簇间/簇内的粒度后,结构会不会变?

**先厘清定义(我上一条表述不够精确)**:
  * 簇的定义就是执行签名 ⇒ **同簇内执行结果 100% 相同,这是构造决定的,不是发现**
  * 第 33.4 节报的"直径中位数 0.000"量的是 **AST v2 规范形上的 token 级归一化编辑距离**
    (别名解析回表名、裸列名按 schema 归属、WHERE 连接搬进 JOIN ON、表序/等值序归一、
     COUNT(*) 归一)。中位 0.000 = **成员的规范化 SQL 逐字相同**。
  ⇒ 所以"对错同形"说的是 **AST 结构**,不是执行结果。这是比"结果相同"强得多的陈述。

本脚本:
  A. 精确量化:胜出簇里成员 AST 全同的比例,按胜出簇正确/错误分开
  B. 把粒度换一换,看结构画面是否改变:
     簇间 = 行集合(忽略列数与列名) / (行, 列数)现规则 / (行, 列数, 列名)最细
     簇内 = 列名多数票(现规则,本质是执行侧多数票)/ 行多重集多数票 / AST 多数票 / 最小索引
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
sys.path.insert(0, 'src/experiments/e081_contrastive')
from ast_v2 import ast2  # noqa

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(rows=tuple(sorted(e.rows)), ncol=len(e.columns),
                 cols=tuple(c.lower() for c in e.columns))
    return _E[k]
for r in R:
    for c in r['cands']:
        c['ast'] = ast2(c['sql'] or '', r['db_id'])
        c['ex'] = ex(c['sql'], r['db_id'])
def toks(s): return re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|\d+|\S", s or '')
def dist(a, b):
    a, b = toks(a), toks(b)
    if not a and not b: return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b), 1)
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)

# ---------------- A. "同形"的精确含义 ----------------
def sig_cur(c):
    e = c['ex']
    if e is None: return None
    return (e['rows'], e['ncol']) if e['rows'] else ((), e['cols'])
print('=== A. "对错同形"到底同的是什么 ===')
ident_y, ident_n, diam_y, diam_n, sz_y, sz_n = [], [], [], [], [], []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        s = sig_cur(c)
        if s is not None: g[s].append(i)
    if not g: continue
    top = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(top) < 2: continue
    ok = any(r['cands'][i]['ts'] for i in top)
    ks = {r['cands'][i]['ast'] for i in top}
    d = max((dist(r['cands'][a]['ast'], r['cands'][b]['ast'])
             for a, b in itertools.combinations(top, 2)), default=0.0)
    (ident_y if ok else ident_n).append(len(ks) == 1)
    (diam_y if ok else diam_n).append(d)
    (sz_y if ok else sz_n).append(len(top))
print(f'  多成员胜出簇:含正确 {len(ident_y)} 个 / 全错 {len(ident_n)} 个'
      f'(平均成员数 {np.mean(sz_y):.2f} / {np.mean(sz_n):.2f})')
print(f'\n  {"":16s} {"执行结果相同":>12s} {"AST 规范形全同":>14s} {"AST 直径均值":>12s} {"直径中位":>9s}')
print(f'  {"胜出簇含正确":16s} {"100%(定义)":>12s} {100*np.mean(ident_y):13.1f}% '
      f'{np.mean(diam_y):12.3f} {np.median(diam_y):9.3f}')
print(f'  {"胜出簇全错":16s} {"100%(定义)":>12s} {100*np.mean(ident_n):13.1f}% '
      f'{np.mean(diam_n):12.3f} {np.median(diam_n):9.3f}')
print(f'\n  ⇒ **执行结果相同是簇的定义,不是发现。真正的发现是 AST 规范形也全同:**')
print(f'    含正确的胜出簇 {100*np.mean(ident_y):.1f}% 成员逐字同形,全错的 {100*np.mean(ident_n):.1f}% ——'
      f'差 {100*(np.mean(ident_n)-np.mean(ident_y)):+.1f}pp,两者都过半 ⇒ 同形程度对错几乎一致。')

# ---------------- B. 换粒度 ----------------
print('\n=== B. 换簇间/簇内粒度,结构画面是否改变 ===')
def sig_of(c, mode):
    e = c['ex']
    if e is None: return None
    if mode == 'rows':    return (e['rows'],)                      # 只按行集合
    if mode == 'rowcol':  return (e['rows'], e['ncol']) if e['rows'] else ((), e['cols'])
    if mode == 'full':    return (e['rows'], e['ncol'], e['cols'])  # 行+列数+列名
def pick_in(mem, r, how):
    if len(mem) < 2: return min(mem)
    if how == 'first': return min(mem)
    if how == 'colmaj':                                   # 现规则:列名多数票(执行侧)
        cc = Counter(r['cands'][i]['ex']['cols'] for i in mem if r['cands'][i]['ex'])
        if cc:
            t = max(cc.items(), key=lambda kv: kv[1])[0]
            mem = [i for i in mem if r['cands'][i]['ex'] and r['cands'][i]['ex']['cols'] == t] or mem
    elif how == 'rowmaj':                                 # 行多重集多数票
        cc = Counter(r['cands'][i]['ex']['rows'] for i in mem if r['cands'][i]['ex'])
        if cc:
            t = max(cc.items(), key=lambda kv: kv[1])[0]
            mem = [i for i in mem if r['cands'][i]['ex'] and r['cands'][i]['ex']['rows'] == t] or mem
    elif how == 'astmaj':                                 # AST 规范形多数票
        cc = Counter(r['cands'][i]['ast'] for i in mem)
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if r['cands'][i]['ast'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
def run(smode, how):
    out = []
    for r in R:
        g = defaultdict(list)
        for i, c in enumerate(r['cands']):
            s = sig_of(c, smode)
            if s is not None: g[s].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        top = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        out.append(r['cands'][pick_in(top, r, how)]['ts'])
    return np.array(out, int)
base = run('rowcol', 'colmaj')
print(f'  {"簇间粒度":22s} {"簇内规则":18s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
for sm, smn in (('rows', '行集合(忽略列数/列名)'), ('rowcol', '(行,列数)现规则'),
                ('full', '(行,列数,列名)最细')):
    for how, hn in (('colmaj', '列名多数票(现)'), ('rowmaj', '行多重集多数票'),
                    ('astmaj', 'AST 规范形多数票'), ('first', '候选优先序')):
        v = run(sm, how)
        w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
        chi = (w - l) ** 2 / max(w + l, 1)
        star = ' ←现部署' if (sm == 'rowcol' and how == 'colmaj') else ''
        print(f'  {smn:22s} {hn:18s} {100*v.mean():7.2f} {100*(v.mean()-base.mean()):+6.2f} '
              f'{w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}{star}')
