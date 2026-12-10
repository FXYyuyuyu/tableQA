#!/usr/bin/env python3
"""Q3:"正确的 SQL 往往对应唯一合理的逻辑结构" —— 从结构角度构造簇间机制。

为什么这不是重复第 8 节:那次是**候选级**配对 AUC(同轮 正确候选 vs 错误候选),46 维里虽然含
"簇规模/组成/margin",但没有任何**簇内结构收敛**的量。本脚本把判别单位换成**簇**,并加入
只有簇才定义得出的结构量:

  收敛类  簇内成员的 SQL 骨架有多少种(多条不同推理路径落到同一答案 = 强证据?还是巧合?)
          簇内两两归一化编辑距离(Q4 测过 (对,对) 0.071 vs (错,错) 0.274,但那是候选对,不是簇)
  最小性  FROM/JOIN 里出现却没被 SELECT/WHERE/GROUP/ORDER 引用的表数(冗余连接)
          join 数、表数、是否子查询、是否 DISTINCT/GROUP BY/聚合
  一致性  簇内成员在 表集合/投影列/join 数/聚合 上是否完全一致
  形状    结果行数、列数、是否单行、是否单列
  规模    簇大小、占比、与次大簇差(基线,现规则只用这个)

度量 = **轮内簇对 AUC**(正确簇 vs 错误簇),0.5 = 零信息;再用逐对话 GroupKFold 的 GBDT 看
排序改善能否兑现成 QM-TS。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
FAM = {'e055_retr_k6': 'R', 'e054_retrieval': 'R', 'e056_retr_k8': 'R', 'e057_retr_embed': 'R',
       'e005_full_qwen': 'N', 'e007_mult_qwen': 'N', 'e020_think_iso_retrieval': 'I',
       'NL_only': 'L'}


def norm(s): return re.sub(r'\s+', ' ', (s or '').strip().lower())


def skel(s):
    """SQL 骨架:去掉字面量与列名,只留结构关键词序列。"""
    t = norm(s)
    t = re.sub(r"'[^']*'", 'V', t); t = re.sub(r'\b\d+(\.\d+)?\b', 'N', t)
    return ' '.join(re.findall(r'\b(select|distinct|from|join|on|where|and|or|group|by|having|'
                               r'order|asc|desc|limit|union|intersect|except|count|sum|avg|min|max|'
                               r'not|in|like|between|exists)\b|[(),*]', t))


def lev(a, b):
    a, b = a.split(), b.split()
    if not a and not b: return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b), 1)


def tables_of(s):
    return set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', norm(s)))


def proj_of(s):
    m = re.search(r' select (?:distinct )?(.*?) from ', ' ' + norm(s) + ' ')
    return tuple(sorted(re.sub(r'^t\d+\.', '', x.strip()) for x in m.group(1).split(',') if x.strip())) \
        if m else ()


def used_tables(s):
    """表别名/表名在 SELECT/WHERE/GROUP/ORDER 里被引用过的集合(粗粒度:出现在 FROM 之外的地方)。"""
    t = norm(s)
    head = re.split(r'\bfrom\b', t, 1)[0]
    tail = ''
    m = re.search(r'\b(where|group by|having|order by)\b', t)
    if m: tail = t[m.start():]
    body = head + ' ' + tail
    return {x for x in tables_of(s) if x in body} | \
           {a for a in re.findall(r'\bt\d\b', body)}


def feats_cluster(members, r):
    """簇级特征。members = 候选下标列表。"""
    sqls = [r['cands'][i]['sql'] for i in members]
    sk = [skel(s) for s in sqls]
    n = len(members)
    pairs = list(itertools.combinations(range(n), 2))
    tight = float(np.mean([lev(sk[a], sk[b]) for a, b in pairs])) if pairs else 0.0
    tsets = [tables_of(s) for s in sqls]
    projs = [proj_of(s) for s in sqls]
    njoin = [norm(s).count(' join ') for s in sqls]
    redundant = []
    for s, ts in zip(sqls, tsets):
        u = used_tables(s)
        # 别名映射:t1..tn 视为已用,无法精确对回表名时保守记 0
        redundant.append(max(0, len(ts) - max(len(u & ts), 1)) if not re.search(r'\bas t\d\b', norm(s))
                         else 0)
    c0 = r['cands'][members[0]]
    return dict(
        size=n, frac=n / 8.0,
        n_skel=len(set(sk)), skel_frac=len(set(sk)) / n,
        tight=tight,
        same_tables=float(len(set(map(frozenset, tsets))) == 1),
        same_proj=float(len(set(projs)) == 1),
        same_njoin=float(len(set(njoin)) == 1),
        n_fam=len({FAM[NAMES[i]] for i in members}),
        mean_join=float(np.mean(njoin)), mean_tab=float(np.mean([len(t) for t in tsets])),
        mean_red=float(np.mean(redundant)),
        sub=float(np.mean([norm(s).count('select') > 1 for s in sqls])),
        dist=float(np.mean(['distinct' in norm(s) for s in sqls])),
        grp=float(np.mean([bool(re.search(r'\bgroup by\b', norm(s))) for s in sqls])),
        agg=float(np.mean([bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', norm(s))) for s in sqls])),
        star=float(np.mean(['*' in proj_of(s) or proj_of(s) == ('*',) for s in sqls])),
        n_proj=float(np.mean([len(proj_of(s)) for s in sqls])),
        length=float(np.mean([len(norm(s)) for s in sqls])),
        n_rows=c0['n_rows'], n_cols=c0.get('n_cols', 0),
        one_row=float(c0['n_rows'] == 1), one_col=float(c0.get('n_cols', 0) == 1),
    )


rows = []
for qi, r in enumerate(R):
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    if len(g) < 2: continue
    sizes = sorted((len(v) for v in g.values()), reverse=True)
    for s, mem in g.items():
        f = feats_cluster(mem, r)
        f['margin'] = len(mem) - (sizes[1] if len(mem) == sizes[0] else sizes[0])
        f['is_top'] = float(len(mem) == sizes[0])
        f['y'] = float(any(r['cands'][i]['ts'] for i in mem))
        f['q'] = qi; f['d'] = r['dialog_id']; f['mem'] = mem
        rows.append(f)

FEAT = [k for k in rows[0] if k not in ('y', 'q', 'd', 'mem')]
X = np.array([[f[k] for k in FEAT] for f in rows], float)
Y = np.array([f['y'] for f in rows])
Q = np.array([f['q'] for f in rows])
print(f'有分歧的轮 {len(set(Q))},簇 {len(rows)},其中含正确候选的簇 {int(Y.sum())} '
      f'({100*Y.mean():.1f}%)')

# ---- 轮内簇对 AUC ----
pairs = []
for q in set(Q):
    idx = np.where(Q == q)[0]
    pos = [i for i in idx if Y[i]]; neg = [i for i in idx if not Y[i]]
    pairs += [(a, b) for a in pos for b in neg]
print(f'轮内 (正确簇, 错误簇) 配对 {len(pairs)}')


def auc(col):
    v = X[:, FEAT.index(col)]
    w = sum((v[a] > v[b]) + 0.5 * (v[a] == v[b]) for a, b in pairs)
    return w / len(pairs)


print('\n=== 单特征轮内簇对 AUC(0.5 = 零信息)===')
for k in sorted(FEAT, key=lambda k: -abs(auc(k) - 0.5)):
    a = auc(k)
    star = ' ★' if abs(a - 0.5) >= 0.08 else ''
    print(f'  {k:12s} {a:.3f}{star}')

# ---------------- 控制簇大小 ----------------
SZ = X[:, FEAT.index('size')]
eq = [(a, b) for a, b in pairs if SZ[a] == SZ[b]]
ov = [(a, b) for a, b in pairs if SZ[a] < SZ[b]]     # 正确簇比错误簇小 = 现规则必然选错的配对
print(f'\n=== 控制簇大小 ===')
print(f'  同规模配对 {len(eq)}  |  正确簇更小的配对 {len(ov)}(这些是现规则**必须被推翻**才能救的)')


def auc_on(col, ps):
    if not ps: return float('nan')
    v = X[:, FEAT.index(col)]
    return sum((v[a] > v[b]) + 0.5 * (v[a] == v[b]) for a, b in ps) / len(ps)


print(f'\n  {"特征":12s} {"同规模AUC":>10s} {"正确簇更小AUC":>13s}')
for k in sorted(FEAT, key=lambda k: -abs((auc_on(k, eq) if eq else .5) - 0.5)):
    if k in ('size', 'frac', 'is_top'): continue
    a1, a2 = auc_on(k, eq), auc_on(k, ov)
    m = ' ★' if abs(a1 - 0.5) >= 0.08 else ''
    print(f'  {k:12s} {a1:10.3f} {a2:13.3f}{m}')

# ---------------- 能否兑现:逐对话 GroupKFold ----------------
print('\n=== 学习式簇级排序器(逐对话 5 折 GroupKFold,无窥视)===')
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
except Exception as e:
    print('  sklearn 不可用:', e); sys.exit(0)
D = np.array([f['d'] for f in rows])
oof = np.zeros(len(rows))
for tr, te in GroupKFold(n_splits=5).split(X, Y, groups=D):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4,
                                       random_state=0).fit(X[tr], Y[tr])
    oof[te] = m.predict_proba(X[te])[:, 1]
print(f'  折外簇级 AUC {roc_auc_score(Y, oof):.3f}')
w = sum((oof[a] > oof[b]) + 0.5 * (oof[a] == oof[b]) for a, b in pairs) / len(pairs)
print(f'  折外**轮内簇对** AUC {w:.3f}  (同规模 '
      f'{sum((oof[a]>oof[b])+0.5*(oof[a]==oof[b]) for a,b in eq)/max(len(eq),1):.3f}, '
      f'正确簇更小 {sum((oof[a]>oof[b])+0.5*(oof[a]==oof[b]) for a,b in ov)/max(len(ov),1):.3f})')

# 兑现成 QM-TS:用折外分数选簇,簇内沿用当前规则
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}
def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db); _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]
def form(s):
    s = ' ' + norm(s) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def rep(mem, r):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))

byq = defaultdict(list)
for i, f in enumerate(rows): byq[f['q']].append(i)
base = []; learn = []
for qi, r in enumerate(R):
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    if not g:
        base.append(r['cands'][0]['ts']); learn.append(r['cands'][0]['ts']); continue
    mem_b = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    base.append(r['cands'][rep(mem_b, r)]['ts'])
    if qi in byq:
        j = max(byq[qi], key=lambda i: oof[i])
        mem_l = rows[j]['mem']
    else:
        mem_l = mem_b
    learn.append(r['cands'][rep(mem_l, r)]['ts'])
base = np.array(base, int); learn = np.array(learn, int)
w = int(((learn == 1) & (base == 0)).sum()); l = int(((learn == 0) & (base == 1)).sum())
print(f'  QM-TS  基线 {100*base.mean():.2f} → 学习式簇选择 {100*learn.mean():.2f} '
      f'(Δ{100*(learn.mean()-base.mean()):+.2f})  赢{w}/输{l} χ²={(w-l)**2/max(w+l,1):.2f}')

# ---------------- 纯结构排序器(剔除一切与规模机械相关的特征)----------------
SIZE_TIED = {'size', 'frac', 'margin', 'is_top', 'n_fam', 'n_skel', 'skel_frac', 'tight'}
SF = [k for k in FEAT if k not in SIZE_TIED]
XS = X[:, [FEAT.index(k) for k in SF]]
oof2 = np.zeros(len(rows))
for tr, te in GroupKFold(n_splits=5).split(XS, Y, groups=D):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4,
                                       random_state=0).fit(XS[tr], Y[tr])
    oof2[te] = m.predict_proba(XS[te])[:, 1]
def pa(sc, ps): return sum((sc[a] > sc[b]) + 0.5*(sc[a] == sc[b]) for a, b in ps)/max(len(ps), 1)
print(f'\n=== 纯结构排序器({len(SF)} 维,无任何规模特征)===')
print(f'  折外簇级 AUC {roc_auc_score(Y, oof2):.3f}  轮内簇对 {pa(oof2, pairs):.3f}  '
      f'同规模 {pa(oof2, eq):.3f}  正确簇更小 {pa(oof2, ov):.3f}')

# ---------------- 只在并列时用结构(可部署形态)----------------
print('\n=== 只在最大簇并列时用结构打破(可部署形态)===')
tie_n = 0
for sc, tag in ((oof, '全特征'), (oof2, '纯结构')):
    out = []
    for qi, r in enumerate(R):
        g = defaultdict(list)
        for i, c in enumerate(r['cands']):
            if c['sig'] is not None: g[c['sig']].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        mx = max(len(v) for v in g.values())
        top = [s for s, v in g.items() if len(v) == mx]
        if len(top) > 1 and qi in byq:
            if tag == '全特征': tie_n += 1
            idx = {tuple(rows[i]['mem']): i for i in byq[qi]}
            cand = [(sc[idx[tuple(g[s])]], s) for s in top if tuple(g[s]) in idx]
            s = max(cand)[1] if cand else min(top, key=lambda s: min(g[s]))
        else:
            s = max(top, key=lambda s: -min(g[s]))
        out.append(r['cands'][rep(g[s], r)]['ts'])
    out = np.array(out, int)
    w = int(((out == 1) & (base == 0)).sum()); l = int(((out == 0) & (base == 1)).sum())
    print(f'  {tag:6s} QM-TS {100*out.mean():6.2f} (Δ{100*(out.mean()-base.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d} χ²={(w-l)**2/max(w+l,1):5.2f}')
print(f'  最大簇并列的轮数 {tie_n}')

# ---------------- 纯结构完全取代规模 ----------------
print('\n=== 完全用结构取代"最大簇"(不看规模)===')
for sc, tag in ((oof2, '纯结构'), (oof, '全特征')):
    out = []
    for qi, r in enumerate(R):
        g = defaultdict(list)
        for i, c in enumerate(r['cands']):
            if c['sig'] is not None: g[c['sig']].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        if qi in byq:
            j = max(byq[qi], key=lambda i: sc[i]); mem = rows[j]['mem']
        else:
            mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        out.append(r['cands'][rep(mem, r)]['ts'])
    out = np.array(out, int)
    print(f'  {tag:6s} QM-TS {100*out.mean():6.2f} (Δ{100*(out.mean()-base.mean()):+5.2f})')
print(f'  对照:只用规模(现规则) {100*base.mean():.2f};簇级 oracle(总选含正确的簇) '
      f'{100*np.mean([any(c["ts"] for c in r["cands"]) for r in R]):.2f}')
