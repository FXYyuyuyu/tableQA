#!/usr/bin/env python3
"""用户三问:
  Q1 8 候选按执行分簇,平均多少簇?多样性是否充足?
  Q2 对簇间错误做四维交叉切片,定位原规则正确率显著低于平均(<60%)的高风险场景
  Q3 新想法:把 SQL 按成分计数编成向量,按向量相似度分簇(或先执行分簇再按向量选代表)

口径:统一用部署规则(收空签名 ((),列名) + 列名多数票 + 形式规则打破平局)。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
RETR = {0, 1, 2, 3}; NT = {4, 5}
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
def sig(c, r):
    e = ex(c['sql'], r['db_id'])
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

G, TOP, PICK, OKV = [], [], [], []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        s = sig(c, r)
        if s is not None: g[s].append(i)
    G.append(g)
    if not g:
        TOP.append([]); PICK.append(0); OKV.append(r['cands'][0]['ts']); continue
    t = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    p = stage2(t, r)
    TOP.append(t); PICK.append(p); OKV.append(r['cands'][p]['ts'])
OKV = np.array(OKV, int)
print(f'部署基线 QM-TS {100*OKV.mean():.2f}\n')

# ================= Q1 分簇统计 =================
print('=' * 76)
print('Q1:8 候选按执行分簇,平均多少簇?多样性够不够?')
print('=' * 76)
nc = np.array([len(g) for g in G])
sz = np.array([len(t) if t else 0 for t in TOP])
print(f'  平均簇数 {nc.mean():.2f}(中位 {int(np.median(nc))});最大簇平均 {sz.mean():.2f}/8')
print(f'  簇数分布:' + '  '.join(f'{k}簇 {int((nc==k).sum())}轮({100*(nc==k).mean():.1f}%)'
                              for k in range(0, 7)))
print(f'  **{100*(nc<=1).mean():.1f}% 的轮次全部 8 个候选给出同一个答案(1 簇)= 零分歧**')
print(f'  最大簇规模分布:' + '  '.join(f'{k}员 {int((sz==k).sum())}'
                                  for k in range(1, 9)))
# 多样性够不够:有分歧的轮上,正确答案在不在池里
dis = nc >= 2
inpool = np.array([any(c['ts'] for c in r['cands']) for r in R])
print(f'\n  有分歧的轮 {dis.sum()}({100*dis.mean():.1f}%):其中正确答案在池中的 '
      f'{100*inpool[dis].mean():.1f}%,规则答对 {100*OKV[dis].mean():.1f}%')
print(f'  零分歧的轮 {(~dis).sum()}:正确答案在池中 {100*inpool[~dis].mean():.1f}%,'
      f'规则答对 {100*OKV[~dis].mean():.1f}%')
print(f'  ⇒ **零分歧轮的正确率 {100*OKV[~dis].mean():.1f}% —— 八个候选一致时基本就对;'
      f'\n    多样性的问题不在"不够",而在"有分歧时选不对"({100*OKV[dis].mean():.1f}%)。**')
# 若加入更多候选,簇数会不会上升
print(f'  参考:8 候选去重后平均只产生 {nc.mean():.2f} 个不同答案 ⇒ '
      f'**有效独立假设数 ≈ {nc.mean():.2f},远小于 8**')

# ================= Q2 四维交叉切片 =================
print('\n' + '=' * 76)
print('Q2:簇间错误的四维交叉切片(定位原规则正确率 <60% 的高风险场景)')
print('=' * 76)
# 簇间错误 = 正确答案在池中,但不在被选中的簇
cross = []
for q, r in enumerate(R):
    if OKV[q] or not TOP[q] or not inpool[q]: cross.append(False); continue
    cross.append(not any(r['cands'][i]['ts'] for i in TOP[q]))
cross = np.array(cross)
inner = np.array([(not OKV[q]) and bool(TOP[q]) and inpool[q] and
                  any(R[q]['cands'][i]['ts'] for i in TOP[q]) for q in range(len(R))])
print(f'  失败面:总错 {int((1-OKV).sum())} 轮 = 簇间 {cross.sum()} + 簇内 {inner.sum()} + '
      f'池中无正确 {int((~inpool).sum())} + 其他 '
      f'{int((1-OKV).sum()) - cross.sum() - inner.sum() - int((~inpool).sum())}')
OP = np.array([classify_op(r['question']) for r in R])
sz2 = np.array([sorted((len(v) for v in g.values()), reverse=True) for g in G], dtype=object)
gap = np.array([(s[0] - s[1]) if len(s) >= 2 else 8 for s in sz2])
rfrac = np.array([len(set(t) & RETR) / max(len(t), 1) for t in TOP])
nfrac = np.array([len(set(t) & NT) / max(len(t), 1) for t in TOP])
base_acc = OKV.mean()
def slice_report(name, keys, labels):
    print(f'\n  ── {name} ──')
    print(f'  {"切片":22s} {"轮数":>5s} {"原规则正确率":>10s} {"簇间错率":>8s} {"相对全局":>8s}')
    for lab, m in zip(labels, keys):
        if m.sum() < 15: continue
        acc = OKV[m].mean()
        flag = '  ★高风险' if acc < 0.60 else ''
        print(f'  {lab:22s} {m.sum():5d} {100*acc:10.2f} {100*cross[m].mean():8.2f} '
              f'{100*(acc-base_acc):+8.2f}{flag}')
slice_report('维度1 查询类型 classify_op',
             [OP == o for o in ('SCRATCH', 'REFINE', 'AGGREGATE', 'SORT', 'SET')],
             ['SCRATCH', 'REFINE', 'AGGREGATE', 'SORT', 'SET'])
slice_report('维度2a 最大簇规模',
             [sz == k for k in (2, 3, 4, 5, 6, 7, 8)],
             [f'最大簇 {k} 员' for k in (2, 3, 4, 5, 6, 7, 8)])
slice_report('维度2b 前两簇规模差',
             [(gap == 0) & (nc >= 2), (gap == 1) & (nc >= 2), (gap == 2) & (nc >= 2),
              (gap >= 3) & (nc >= 2)],
             ['规模差 0(并列)', '规模差 1', '规模差 2', '规模差 ≥3'])
slice_report('维度3a 最大簇中检索类占比',
             [(rfrac <= 0.5) & dis, (rfrac > 0.5) & (rfrac < 0.7) & dis,
              (rfrac >= 0.7) & (rfrac < 1.0) & dis, (rfrac >= 1.0) & dis],
             ['检索占比 ≤50%', '检索占比 50-70%', '检索占比 70-99%', '检索占比 100%'])
slice_report('维度3b 最大簇中 no-think 占比',
             [(nfrac == 0) & dis, (nfrac > 0) & (nfrac < 0.3) & dis, (nfrac >= 0.3) & dis],
             ['无 no-think', 'no-think <30%', 'no-think ≥30%'])
# 维度4 错误模式
print(f'\n  ── 维度4 簇间错误的两种模式({cross.sum()} 轮)──')
mode1 = mode2 = 0; d_list = []
for q in np.where(cross)[0]:
    r = R[q]; g = G[q]
    cs = [len(v) for k_, v in g.items() if any(r['cands'][i]['ts'] for i in v)]
    if not cs: continue
    d = len(TOP[q]) - max(cs)
    d_list.append(d)
    if d >= 2: mode1 += 1
    else: mode2 += 1
print(f'  ① 多数派错(错误簇比正确簇大 ≥2 票):{mode1} 轮({100*mode1/max(mode1+mode2,1):.1f}%)')
print(f'  ② 接近(差 ≤1 票,正确簇只是略小):{mode2} 轮({100*mode2/max(mode1+mode2,1):.1f}%)')
print(f'  票差分布:' + '  '.join(f'差{k} {sum(1 for x in d_list if x==k)}轮'
                             for k in range(0, 8) if sum(1 for x in d_list if x == k)))
print(f'  ⇒ 主流是**{"多数派错" if mode1 > mode2 else "接近"}**;'
      f'②(差≤1)是唯一"改一票就能翻盘"的部分 = {mode2} 轮 = {100*mode2/len(R):.2f}pp')

# ================= Q3 SQL 成分向量 =================
print('\n' + '=' * 76)
print('Q3:把 SQL 按成分计数编成向量,用向量相似度参与分簇/选择')
print('=' * 76)
import sqlglot
from sqlglot import exp
COMP = ('select项', 'from表', 'join', 'where条件', 'group项', 'having', 'order项',
        'limit', '子查询', '聚合', 'distinct', '集合op', '字面量', '列引用', '通配*')
def vec(sql, db):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    sel = t.find(exp.Select)
    def conj(n):
        if n is None: return 0
        c = 0
        def f(x):
            nonlocal c
            if isinstance(x, exp.And): f(x.left); f(x.right)
            else: c += 1
        f(n.this if isinstance(n, exp.Where) else n)
        return c
    return np.array([
        len(sel.expressions) if sel else 0,
        len(list(t.find_all(exp.Table))),
        len(sel.args.get('joins') or []) if sel else 0,
        conj(sel.args.get('where')) if sel else 0,
        len((sel.args.get('group').expressions if sel and sel.args.get('group') else [])),
        conj(sel.args.get('having')) if sel and sel.args.get('having') else 0,
        len((sel.args.get('order').expressions if sel and sel.args.get('order') else [])),
        1 if (sel and sel.args.get('limit')) else 0,
        max(0, len(list(t.find_all(exp.Select))) - 1),
        len([x for x in t.find_all(exp.AggFunc)]),
        1 if (sel and sel.args.get('distinct')) else 0,
        len(list(t.find_all(exp.Union))) + len(list(t.find_all(exp.Intersect)))
        + len(list(t.find_all(exp.Except))),
        len(list(t.find_all(exp.Literal))),
        len(list(t.find_all(exp.Column))),
        len(list(t.find_all(exp.Star))),
    ], float)
V = []
for r in R:
    V.append([vec(c['sql'] or '', r['db_id']) for c in r['cands']])
miss = sum(1 for vv in V for x in vv if x is None)
print(f'  解析失败的候选-轮次:{miss}/{len(R)*8}')
def cos(a, b):
    if a is None or b is None: return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 1.0
def vdist(a, b): return 1.0 - cos(a, b)

def link(mem, q, tau):
    par = {i: i for i in mem}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a in mem:
        for b in mem:
            if a < b and vdist(V[q][a], V[q][b]) <= tau: par[find(a)] = find(b)
    o = defaultdict(list)
    for i in mem: o[find(i)].append(i)
    return list(o.values())

def run(mode, tau=0.05):
    out = []
    for q, r in enumerate(R):
        g = G[q]
        if not g: out.append(r['cands'][0]['ts']); continue
        if mode == 'vec_first':          # 先按向量分簇 → 簇内按执行签名多数 → 列名多数票
            allc = [i for i in range(8) if sig(r['cands'][i], r) is not None]
            if not allc: out.append(r['cands'][0]['ts']); continue
            cls = link(allc, q, tau)
            big = max(cls, key=lambda c: (len(c), -min(c)))
            h = defaultdict(list)
            for i in big: h[sig(r['cands'][i], r)].append(i)
            mem = h[max(h, key=lambda s: (len(h[s]), -min(h[s])))]
        elif mode == 'exec_then_vec':    # 先执行分簇 → 簇内用向量 medoid 选代表
            mem = TOP[q]
            if len(mem) >= 2:
                med = min(mem, key=lambda i: sum(vdist(V[q][i], V[q][j]) for j in mem if j != i))
                out.append(r['cands'][med]['ts']); continue
        elif mode == 'joint':            # 签名 ∧ 向量簇(细化)
            allc = [i for i in range(8) if sig(r['cands'][i], r) is not None]
            h = defaultdict(list)
            for i in allc:
                cid = next(k for k, c in enumerate(link(allc, q, tau)) if i in c)
                h[(sig(r['cands'][i], r), cid)].append(i)
            if not h: out.append(r['cands'][0]['ts']); continue
            mem = h[max(h, key=lambda s: (len(h[s]), -min(h[s])))]
        elif mode == 'vec_tie':          # 执行分簇 → 列名多数票 → 向量紧致度打破平局
            mem = TOP[q]
            if len(mem) >= 2:
                cc = Counter(ex(r['cands'][i]['sql'], r['db_id'])['cols'] for i in mem
                             if ex(r['cands'][i]['sql'], r['db_id']))
                if cc:
                    t_ = max(cc.items(), key=lambda kv: kv[1])[0]
                    mem = [i for i in mem if ex(r['cands'][i]['sql'], r['db_id'])
                           and ex(r['cands'][i]['sql'], r['db_id'])['cols'] == t_] or mem
                if len(mem) > 1:
                    mem = [min(mem, key=lambda i: sum(vdist(V[q][i], V[q][j])
                                                      for j in TOP[q] if j != i))]
        out.append(r['cands'][stage2(mem, r)]['ts'])
    return np.array(out, int)

print(f'\n  {"用法":34s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
for mode, nm, taus in (('vec_first', '① 先向量分簇 → 簇内执行多数', (0.02, 0.05, 0.10, 0.20)),
                       ('joint', '② 执行签名 ∧ 向量簇(细化)', (0.02, 0.05, 0.10)),
                       ('exec_then_vec', '③ 执行分簇 → 向量 medoid 选代表', (0.0,)),
                       ('vec_tie', '④ 执行分簇 → 列名多数 → 向量打破平局', (0.0,))):
    for tau in taus:
        v = run(mode, tau)
        w = int(((v == 1) & (OKV == 0)).sum()); l = int(((v == 0) & (OKV == 1)).sum())
        chi = (w - l) ** 2 / max(w + l, 1)
        lab = f'{nm} τ={tau}' if tau else nm
        print(f'  {lab:34s} {100*v.mean():7.2f} {100*(v.mean()-OKV.mean()):+6.2f} '
              f'{w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')

# 向量判别力:轮内簇对 AUC
print('\n  向量的簇级判别力(轮内 正确簇 vs 错误簇 配对 AUC):')
pairs = []
for q, r in enumerate(R):
    g = G[q]
    if len(g) < 2: continue
    for s1, m1 in g.items():
        for s2, m2 in g.items():
            if s1 == s2: continue
            y1 = any(r['cands'][i]['ts'] for i in m1); y2 = any(r['cands'][i]['ts'] for i in m2)
            if y1 and not y2: pairs.append((q, m1, m2))
def cohesion(q, m):
    if len(m) < 2: return 1.0
    return float(np.mean([cos(V[q][a], V[q][b]) for a, b in itertools.combinations(m, 2)]))
for nm, f in (('簇内向量余弦均值(紧致度)', cohesion),
              ('簇规模(对照)', lambda q, m: len(m))):
    a = sum((f(q, m1) > f(q, m2)) + 0.5 * (f(q, m1) == f(q, m2)) for q, m1, m2 in pairs) / len(pairs)
    print(f'    {nm:26s} AUC {a:.3f}')
print(f'    (n={len(pairs)} 对)')
