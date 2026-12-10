#!/usr/bin/env python3
"""唯一未测过的轴:**对话级联合选择**。

迄今所有选择机制都是**逐轮独立**的:每轮各自选最大簇。但 IM 解剖(第 34.8 节)显示
级联代价 30.55pp、119 段对话只错一轮 —— 说明**轮与轮之间存在约束,而现机制完全没用它**。

联合选择 = 在整段对话的候选格上做一次推断,目标 = Σ(逐轮共识分) + λ·Σ(跨轮一致性分),
而不是逐轮 argmax。这在本项目的"多轮"主张上是唯一还没碰过的机制类。

先测两件事,决定值不值得做:
  A **上界**:若允许对话级联合选择(每轮仍只能从池内 8 个里选),IM/QM 的天花板是多少?
     —— 这与逐轮 oracle 相同(联合不改变可达集合),所以真正要问的是 B
  B **信息**:跨轮一致性能否区分同轮的对/错候选?
     特征:与**前一轮被选中答案**的 结果集关系 / 列名重叠 / 表集合重叠 / SQL 编辑距离,
     以及与**后一轮**的同类关系(离线可用,在线不可用,作上界参考)
     度量 = 轮内配对 AUC(同轮 正确候选 vs 错误候选)。0.5 = 零信息。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(rows=set(e.rows), ncol=len(e.columns),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows))
    return _E[k]
def sg(sql, db):
    e = exq(sql, db)
    return None if e is None else ((tuple(sorted(e['rows'])), e['ncol']) if e['rows']
                                   else ((), e['cols']))
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def choose(sqls, r):
    g = defaultdict(list)
    for i, s in enumerate(sqls):
        x = sg(s, r['db_id'])
        if x is not None: g[x].append(i)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(sqls[i], r['db_id'])['cols'] for i in mem if exq(sqls[i], r['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(sqls[i], r['db_id'])
               and exq(sqls[i], r['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(sqls[i])), -i))
PICK = [choose([c['sql'] for c in r['cands']], r) for r in R]
base = np.array([R[q]['cands'][PICK[q]]['ts'] for q in range(len(R))], int)
bydlg = defaultdict(list)
for q, r in enumerate(R): bydlg[str(r['dialog_id'])].append(q)
for d in bydlg: bydlg[d].sort(key=lambda q: R[q]['turn_id'])
IM = np.mean([all(base[q] for q in v) for v in bydlg.values()])
print(f'逐轮独立:QM-TS {100*base.mean():.2f}  IM-TS {100*IM:.2f}')

# ---------------- A 上界 ----------------
orc = np.array([any(c['ts'] for c in r['cands']) for r in R], int)
IMo = np.mean([all(orc[q] for q in v) for v in bydlg.values()])
print(f'池 oracle(逐轮):QM {100*orc.mean():.2f}  IM {100*IMo:.2f}')
print(f'  ⇒ 联合选择不改变可达集合,IM 天花板仍是 {100*IMo:.2f};'
      f'相对现状 IM 空间 {100*(IMo-IM):+.2f}pp')

# ---------------- B 跨轮一致性的判别力 ----------------
def rel(a, b):
    """a 相对 b 的结果集关系。"""
    if a is None or b is None: return 'na'
    A, B = a['rows'], b['rows']
    if A == B: return 'eq'
    if A < B: return 'sub'
    if A > B: return 'sup'
    if A & B: return 'ovl'
    return 'dis'
REL = ['eq', 'sub', 'sup', 'ovl', 'dis', 'na']
def feats(i, q, prev_q, prev_sql):
    r = R[q]; s = r['cands'][i]['sql']
    e = exq(s, r['db_id'])
    pe = exq(prev_sql, R[prev_q]['db_id']) if prev_q is not None else None
    f = {}
    rl = rel(e, pe)
    for k in REL: f[f'rel_{k}'] = 1.0 if rl == k else 0.0
    f['col_ovl'] = (len(set(e['cols']) & set(pe['cols'])) / max(len(set(e['cols']) | set(pe['cols'])), 1)
                    if e and pe else 0.0)
    def tabs(x): return set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)',
                                       re.sub(r'\s+', ' ', (x or '').lower())))
    ta, tb = tabs(s), tabs(prev_sql)
    f['tab_ovl'] = len(ta & tb) / max(len(ta | tb), 1) if (ta or tb) else 1.0
    def toks(x): return re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|\d+|\S", (x or '').lower())
    A, B = toks(s), toks(prev_sql)
    if not A and not B: f['sql_sim'] = 1.0
    else:
        prev = list(range(len(B) + 1))
        for ii, x in enumerate(A, 1):
            cur = [ii]
            for jj, y in enumerate(B, 1):
                cur.append(min(prev[jj] + 1, cur[jj-1] + 1, prev[jj-1] + (x != y)))
            prev = cur
        f['sql_sim'] = 1.0 - prev[-1] / max(len(A), len(B), 1)
    f['nrow_ratio'] = (min(e['n'], pe['n']) / max(e['n'], pe['n'], 1)) if e and pe else 0.0
    return f
pairs = []
for d, qs in bydlg.items():
    for k in range(1, len(qs)):
        q, pq = qs[k], qs[k-1]
        psql = R[pq]['cands'][PICK[pq]]['sql']      # 在线可用:前一轮**被选中**的答案
        pos = [i for i in range(8) if R[q]['cands'][i]['ts']]
        neg = [i for i in range(8) if not R[q]['cands'][i]['ts']]
        if not pos or not neg: continue
        for a in pos:
            for b in neg:
                pairs.append((q, pq, psql, a, b))
print(f'\n=== 跨轮一致性的轮内配对 AUC(与前一轮被选中答案的关系;{len(pairs)} 对)===')
KEYS = [f'rel_{k}' for k in REL] + ['col_ovl', 'tab_ovl', 'sql_sim', 'nrow_ratio']
FA = {}
for q, pq, psql, a, b in pairs:
    for i in (a, b):
        kk = (q, i)
        if kk not in FA: FA[kk] = feats(i, q, pq, psql)
print(f'  {"特征":16s} {"AUC":>7s}')
for kf in KEYS:
    s_ = sum((FA[(q, a)][kf] > FA[(q, b)][kf]) + 0.5 * (FA[(q, a)][kf] == FA[(q, b)][kf])
             for q, _, _, a, b in pairs) / len(pairs)
    star = ' ★' if abs(s_ - 0.5) >= 0.08 else ''
    print(f'  {kf:16s} {s_:7.3f}{star}')
# 组合
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    X, Y, G = [], [], []
    seen = set()
    for q, pq, psql, a, b in pairs:
        for i, y in ((a, 1), (b, 0)):
            if (q, i) in seen: continue
            seen.add((q, i))
            X.append([FA[(q, i)][k] for k in KEYS]); Y.append(y); G.append(R[q]['dialog_id'])
    X, Y, G = np.array(X), np.array(Y), np.array(G)
    oof = np.zeros(len(Y))
    for tr, te in GroupKFold(n_splits=5).split(X, Y, groups=G):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4,
                                           random_state=0).fit(X[tr], Y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    ix = {(q, i): j for j, (q, i) in enumerate(seen)}
    a_ = sum((oof[ix[(q, a)]] > oof[ix[(q, b)]]) + 0.5*(oof[ix[(q, a)]] == oof[ix[(q, b)]])
             for q, _, _, a, b in pairs) / len(pairs)
    print(f'  {"全部组合(折外)":16s} {a_:7.3f}')
except Exception as e:
    print('  sklearn 不可用:', e)
print(f'\n  对照:同签名候选数(现规则用的唯一强信号)轮内 AUC 0.725(第 8 节)')

# ---------------- 决定性:sql_sim 端到端能不能兑现 ----------------
print('\n' + '=' * 74)
print('决定性检验:把 sql_sim(与前轮被选中答案的相似度)真的用起来')
print('=' * 74)
def toks(x): return re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|\d+|\S", (x or '').lower())
def sim(a, b):
    A, B = toks(a), toks(b)
    if not A and not B: return 1.0
    prev = list(range(len(B) + 1))
    for i, x in enumerate(A, 1):
        cur = [i]
        for j, y in enumerate(B, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (x != y)))
        prev = cur
    return 1.0 - prev[-1] / max(len(A), len(B), 1)

def run(mode, lam=1.0):
    """在线因果:逐轮推进,前轮用**本策略自己**选中的 SQL。"""
    sel = {}
    for d, qs in bydlg.items():
        prev_sql = None
        for q in qs:
            r = R[q]; sq = [c['sql'] for c in r['cands']]
            g = defaultdict(list)
            for i, s in enumerate(sq):
                x = sg(s, r['db_id'])
                if x is not None: g[x].append(i)
            if not g:
                sel[q] = 0; prev_sql = sq[0]; continue
            if prev_sql is None or mode == 'base':
                key = lambda s: (len(g[s]), -min(g[s]))
            elif mode == 'weight':          # 簇分 = 票数 + λ·平均相似度
                key = lambda s: (len(g[s]) + lam * np.mean([sim(sq[i], prev_sql) for i in g[s]]),
                                 -min(g[s]))
            elif mode == 'tiebreak':        # 票数优先,并列时看相似度
                key = lambda s: (len(g[s]), np.mean([sim(sq[i], prev_sql) for i in g[s]]), -min(g[s]))
            mem = g[max(g, key=key)]
            if len(mem) >= 2:
                cc = Counter(exq(sq[i], r['db_id'])['cols'] for i in mem if exq(sq[i], r['db_id']))
                if cc:
                    t = max(cc.items(), key=lambda kv: kv[1])[0]
                    mem = [i for i in mem if exq(sq[i], r['db_id'])
                           and exq(sq[i], r['db_id'])['cols'] == t] or mem
                if mode == 'inner' and len(mem) > 1 and prev_sql is not None:
                    mem = [max(mem, key=lambda i: (sim(sq[i], prev_sql), -i))]
                best = max(mem, key=lambda i: (float(SIGN @ form(sq[i])), -i))
            else: best = min(mem)
            sel[q] = best; prev_sql = sq[best]
    v = np.array([R[q]['cands'][sel[q]]['ts'] for q in range(len(R))], int)
    im = np.mean([all(v[q] for q in qs) for qs in bydlg.values()])
    return v, im
b, bim = run('base')
print(f'  {"策略":34s} {"QM-TS":>7s} {"Δ":>6s} {"IM-TS":>7s} {"赢/输":>9s}')
print(f'  {"基线(逐轮独立)":34s} {100*b.mean():7.2f} {0.0:+6.2f} {100*bim:7.2f}')
for mode, lam, nm in (('tiebreak', 0, '票数优先,并列看跨轮相似度'),
                      ('inner', 0, '簇内代表改按跨轮相似度'),
                      ('weight', 0.3, '簇分 = 票数 + 0.3×相似度'),
                      ('weight', 0.5, '簇分 = 票数 + 0.5×相似度'),
                      ('weight', 1.0, '簇分 = 票数 + 1.0×相似度'),
                      ('weight', 2.0, '簇分 = 票数 + 2.0×相似度')):
    v, im = run(mode, lam)
    w = int(((v == 1) & (b == 0)).sum()); l = int(((v == 0) & (b == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:34s} {100*v.mean():7.2f} {100*(v.mean()-b.mean()):+6.2f} {100*im:7.2f} '
          f'{w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
print(f'\n  ⇒ 若全线 ≤0,则 sql_sim 的 AUC 0.654 与第 8 节"全部特征 AUC 0.764 → 兑现 +0.00"同型:')
print(f'    排序改善发生在不改变 argmax 的候选对上。')
