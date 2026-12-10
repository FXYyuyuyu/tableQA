#!/usr/bin/env python3
"""跨领域迁移之一、之三:Dawid-Skene 分层偏差校正 + 多视图交叉共识。

用户的批评成立:此前所有机制都在"正向排序"框架内(给簇打分,选更可能对的)。
两个迁移**都不是我此前测过的形式**:
  * 我测过的是**全局固定折扣**(来源独立性加权,同通道第2+个候选计 0.7/0.5/…票)⇒ −0.17~−0.25
    用户提的是 **Dawid-Skene:按查询类型分层、EM 无监督估计每个通道的混淆矩阵**,
    只在该通道容易错的场景降权 —— 这是场景化动态权重,从没测过。
  * 我测过的是**单视图替换/细化**(AST/拓扑/成分向量各自作为聚类关系)⇒ 全负
    用户提的是**多视图交叉验证**:三个视图各自独立聚类各自选簇,按"几个视图同意"定置信度 ——
    这是投票的投票,也从没测过。

Dawid-Skene 形式化(候选=标注者,轮次=样本,执行签名簇=标注值):
  隐变量 t_q ∈ C_q 为该轮真值簇;通道 j 在场景 s 下以概率 a_{j,s} 投给真值簇,
  否则均匀投给其余簇。E 步算 P(t_q=c),M 步更新 a_{j,s}。**全程不使用 gold。**
"""
import json, os, re, sys, sqlite3, hashlib
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
from t2sql import executor
from mtsql.planning.transition import classify_op
from ast_v2 import ast2  # noqa

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            (((tuple(sorted(e.rows)), len(e.columns)) if e.rows
              else ((), tuple(c.lower() for c in e.columns))), tuple(c.lower() for c in e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, r):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(r['cands'][i]['sql'], r['db_id'])[1] for i in mem
                 if exq(r['cands'][i]['sql'], r['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(r['cands'][i]['sql'], r['db_id'])
               and exq(r['cands'][i]['sql'], r['db_id'])[1] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
# 视图 1:执行签名
V1 = []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        e = exq(c['sql'], r['db_id'])
        if e is not None: g[e[0]].append(i)
    V1.append(g)
def top(g): return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else []
base = np.array([R[q]['cands'][stage2(top(V1[q]), R[q])]['ts'] if V1[q]
                 else R[q]['cands'][0]['ts'] for q in range(len(R))], int)
print(f'基线 QM-TS {100*base.mean():.2f}')
OP = np.array([classify_op(r['question']) for r in R])
OPS = sorted(set(OP.tolist()))

# ================= 1. Dawid-Skene =================
print('\n' + '=' * 76)
print('迁移 1:Dawid-Skene 分层偏差校正(EM,无监督,不用 gold)')
print('=' * 76)
def dawid_skene(strata, n_iter=40):
    """strata: 每轮的场景标签数组。返回 a[j][s] 与逐轮的簇后验。"""
    S = sorted(set(strata.tolist()))
    a = {(j, s): 0.7 for j in range(8) for s in S}
    post = [None] * len(R)
    for it in range(n_iter):
        # E 步
        num = defaultdict(float); den = defaultdict(float)
        for q, g in enumerate(V1):
            if not g: continue
            cs = list(g); K = len(cs)
            if K == 1:
                post[q] = {cs[0]: 1.0}
                for j in g[cs[0]]:
                    num[(j, strata[q])] += 1.0; den[(j, strata[q])] += 1.0
                continue
            lp = {}
            for c in cs:
                s_ = 0.0
                for j in range(8):
                    vote = next((cc for cc in cs if j in g[cc]), None)
                    if vote is None: continue
                    aj = a[(j, strata[q])]
                    s_ += np.log(aj if vote == c else max((1 - aj) / (K - 1), 1e-9))
                lp[c] = s_
            m = max(lp.values())
            w = {c: np.exp(lp[c] - m) for c in cs}
            z = sum(w.values())
            post[q] = {c: w[c] / z for c in cs}
            # M 步累积
            for j in range(8):
                vote = next((cc for cc in cs if j in g[cc]), None)
                if vote is None: continue
                num[(j, strata[q])] += post[q][vote]
                den[(j, strata[q])] += 1.0
        newa = {k: min(max(num[k] / max(den[k], 1e-9), 0.05), 0.99) for k in a}
        if max(abs(newa[k] - a[k]) for k in a) < 1e-5:
            a = newa; break
        a = newa
    return a, post
for stname, strata in (('全局(不分层,对照)', np.zeros(len(R), int)),
                       ('按查询类型分层', OP),
                       ('按最大簇规模分层', np.array([min(len(top(g)), 6) if g else 0 for g in V1])),
                       ('按轮深分层', np.array([min(r['turn_id'], 3) for r in R]))):
    a, post = dawid_skene(strata)
    out = []
    for q, g in enumerate(V1):
        if not g: out.append(base[q]); continue
        c = max(post[q], key=lambda x: (post[q][x], -min(g[x])))
        out.append(R[q]['cands'][stage2(g[c], R[q])]['ts'])
    out = np.array(out, int)
    w = int(((out == 1) & (base == 0)).sum()); l = int(((out == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {stname:24s} QM-TS {100*out.mean():6.2f} (Δ{100*(out.mean()-base.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
    if stname == '按查询类型分层':
        print(f'\n    EM 学到的通道可靠度 a[通道][查询类型](无监督估计):')
        print(f'    {"通道":26s} ' + ' '.join(f'{o:>10s}' for o in OPS))
        for j in range(8):
            print(f'    {NAMES[j]:26s} ' + ' '.join(f'{a[(j,o)]:10.3f}' for o in OPS))
        # 与真实正确率对照
        print(f'\n    对照:各通道在各查询类型上的**真实** TS(EM 是否估对了偏差)')
        print(f'    {"通道":26s} ' + ' '.join(f'{o:>10s}' for o in OPS))
        for j in range(8):
            print(f'    {NAMES[j]:26s} ' + ' '.join(
                f'{100*np.mean([R[q]["cands"][j]["ts"] for q in range(len(R)) if OP[q]==o]):10.1f}'
                for o in OPS))
        rho = []
        for o in OPS:
            est = [a[(j, o)] for j in range(8)]
            tru = [np.mean([R[q]['cands'][j]['ts'] for q in range(len(R)) if OP[q] == o])
                   for j in range(8)]
            if np.std(est) > 1e-9 and np.std(tru) > 1e-9:
                rho.append(np.corrcoef(est, tru)[0, 1])
        print(f'\n    ★EM 估计的可靠度 与 真实 TS 的相关(按查询类型平均):r = {np.mean(rho):+.3f}')

# ================= 3. 多视图交叉共识 =================
print('\n' + '=' * 76)
print('迁移 3:多视图交叉共识(执行结果 / AST 结构 / 执行计划,各自独立聚类)')
print('=' * 76)
_P = {}
def plan_h(sql, db):
    k = (db, sql)
    if k in _P: return _P[k]
    if not sql: _P[k] = None; return None
    p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    try:
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
        rows = con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall(); con.close()
    except Exception:
        _P[k] = None; return None
    steps = []
    for r_ in rows:
        d = re.sub(r'\(~\d+ rows?\)', '', str(r_[-1]).lower())
        steps.append(re.sub(r'\s+', ' ', re.sub(r'\bas \w+\b', '', d)).strip())
    _P[k] = hashlib.md5(' | '.join(steps).encode()).hexdigest()[:12] if steps else 'EMPTY'
    return _P[k]
V2, V3 = [], []
for r in R:
    g2, g3 = defaultdict(list), defaultdict(list)
    for i, c in enumerate(r['cands']):
        if exq(c['sql'], r['db_id']) is None: continue
        g2[ast2(c['sql'] or '', r['db_id'])].append(i)
        h = plan_h(c['sql'], r['db_id'])
        if h is not None: g3[h].append(i)
    V2.append(g2); V3.append(g3)
agree_cnt = []
for q in range(len(R)):
    t1 = set(top(V1[q])); t2 = set(top(V2[q])); t3 = set(top(V3[q]))
    n = 1 + int(bool(t1 & t2)) + int(bool(t1 & t3))
    agree_cnt.append(n)
agree_cnt = np.array(agree_cnt)
print(f'  执行视图胜出簇 与 另两个视图胜出簇 的重合数分布:'
      f'{Counter(agree_cnt.tolist())}')
print(f'  {"视图一致数":12s} {"轮数":>5s} {"基线正确率":>9s}')
for n in (1, 2, 3):
    m = agree_cnt == n
    if m.sum(): print(f'  {n:12d} {m.sum():5d} {100*base[m].mean():9.2f}')
pos = base[agree_cnt == 3]; neg = base[agree_cnt == 1]
if len(pos) and len(neg):
    print(f'  ⇒ 三视图一致 {100*pos.mean():.2f}% vs 仅执行视图 {100*neg.mean():.2f}% '
          f'(差 {100*(pos.mean()-neg.mean()):+.2f}pp)')
print(f'\n  端到端:按用户规则(三视图一致→权重加倍;仅执行视图→降权/翻转)')
def mv(mode, dw=0.5):
    out = []
    for q in range(len(R)):
        g = V1[q]
        if not g: out.append(base[q]); continue
        t2 = set(top(V2[q])); t3 = set(top(V3[q]))
        def sc(s):
            mem = set(g[s]); n = 1 + int(bool(mem & t2)) + int(bool(mem & t3))
            if mode == 'weight':  w = {1: dw, 2: 1.0, 3: 2.0}[n]
            elif mode == 'gate':  w = 1.0 if n >= 2 else dw
            else:                 w = 1.0
            return (len(g[s]) * w, -min(g[s]))
        mem = g[max(g, key=sc)]
        out.append(R[q]['cands'][stage2(mem, R[q])]['ts'])
    return np.array(out, int)
for mode, dw, nm in (('weight', 0.5, '三视图一致×2 / 两视图×1 / 单视图×0.5'),
                     ('weight', 0.25, '三视图一致×2 / 两视图×1 / 单视图×0.25'),
                     ('gate', 0.5, '≥2 视图×1 / 仅执行视图×0.5'),
                     ('gate', 0.0, '仅执行视图的簇直接排除')):
    v = mv(mode, dw)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'    {nm:38s} QM-TS {100*v.mean():6.2f} '
          f'(Δ{100*(v.mean()-base.mean()):+5.2f}) 赢{w:3d}/输{l:3d} χ²={chi:5.2f}'
          f'{" SIG" if chi > 3.84 else ""}')
