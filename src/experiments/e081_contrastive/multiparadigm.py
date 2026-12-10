#!/usr/bin/env python3
"""e081 step 38: multi-paradigm retrieval - does adding DIFFERENT retrieval paradigms break the
retrieval channel's error correlation and raise realized accuracy?

The candidates the user proposed (structure-similar, lexical, difficulty/plan-matched) were already
generated in earlier experiments with full 1203-turn coverage, so this needs no new inference:
  e063 BM25 lexical | e062 skeleton/structure | e060 derivation trace | e065 soft shape
  e068 skeleton+join | e018 think, no retrieval | e030 online repair | e064 query plan
  + older no-think retrieval variants (e013/e015/e016/e010/e012)

Reports: error correlation vs the existing retrieval cluster, marginal oracle per candidate, and
realized QM-TS under the current best rule for a range of pools.
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache21.jsonl', encoding='utf-8')]
N = len(R)
NAMES = [c['name'] for c in R[0]['cands']]
IDX = {n: i for i, n in enumerate(NAMES)}
BASE8 = list(range(8))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}


def cols(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def pick(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: return pool[0]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def ev(pool):
    v = np.array([r['cands'][pick(r, pool)]['ts'] for r in R], int)
    orc = 100*np.mean([any(r['cands'][i]['ts'] for i in pool) for r in R])
    return v, orc


# ---------- 1. error correlation ----------
print('=== 1. 与检索簇(e055/054/056/057)的错误相关性 ===')
RC = [0, 1, 2, 3]
def err_agree(a, b):
    """among turns where BOTH are wrong, how often do they make the SAME wrong prediction"""
    both = same = 0
    for r in R:
        ca, cb = r['cands'][a], r['cands'][b]
        if ca['ts'] or cb['ts'] or not ca['sql'] or not cb['sql']: continue
        both += 1
        same += (ca['sig'] is not None and ca['sig'] == cb['sig'])
    return same/max(both, 1), both


print(f'  {"候选":24s} {"单候选TS":>8s} {"与检索簇平均错误一致率":>22s}')
intra = np.mean([err_agree(a, b)[0] for a, b in itertools.combinations(RC, 2)])
print(f'  {"[检索簇内部两两]":24s} {"":>8s} {100*intra:21.1f}%  ← 基准')
rows = []
for nm in NAMES:
    i = IDX[nm]
    if i in RC: continue
    ea = np.mean([err_agree(i, j)[0] for j in RC])
    ts = 100*np.mean([r['cands'][i]['ts'] for r in R])
    rows.append((ea, nm, ts))
for ea, nm, ts in sorted(rows):
    print(f'  {nm:24s} {ts:8.2f} {100*ea:21.1f}%')

# ---------- 2. marginal oracle ----------
base_v, base_or = ev(BASE8)
print(f'\n=== 2. 加入单个新候选的边际(基线 8 候选 QM-TS {100*base_v.mean():.2f} / oracle {base_or:.2f})===')
res = []
for nm in NAMES[8:]:
    i = IDX[nm]
    v, orc = ev(BASE8 + [i])
    w = int(((v == 1) & (base_v == 0)).sum()); l = int(((base_v == 1) & (v == 0)).sum())
    res.append((v.mean(), nm, i, 100*v.mean(), orc, w, l))
print(f'  {"+ 候选":24s} {"QM-TS":>7s} {"Δ":>6s} {"oracle":>7s} {"Δorc":>6s} {"赢":>3s} {"输":>3s}')
for _, nm, i, ts, orc, w, l in sorted(res, reverse=True):
    print(f'  {nm:24s} {ts:7.2f} {ts-100*base_v.mean():+6.2f} {orc:7.2f} {orc-base_or:+6.2f} {w:3d} {l:3d}')

# ---------- 3. pools ----------
print(f'\n=== 3. 池子组合(全部用最优规则)===')
def rep(nm, pool):
    v, orc = ev(pool)
    w = int(((v == 1) & (base_v == 0)).sum()); l = int(((base_v == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:38s} n={len(pool):2d} QM-TS {100*v.mean():6.2f} '
          f'(Δ{100*(v.mean()-base_v.mean()):+5.2f}) oracle {orc:5.2f} 赢{w:3d}/输{l:3d} '
          f'χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
rep('8 候选(现部署)', BASE8)
rep('全部 21 候选', list(range(21)))
for nm in ['e063_bm25', 'e060_derive', 'e065_softshape', 'e018_plain_think_qwen',
           'e062_skeleton_demo', 'e030_online_repair']:
    rep(f'8 + {nm}', BASE8 + [IDX[nm]])
rep('8 + bm25 + derive', BASE8 + [IDX['e063_bm25'], IDX['e060_derive']])
rep('8 + bm25 + softshape', BASE8 + [IDX['e063_bm25'], IDX['e065_softshape']])
rep('8 + bm25 + plain_think', BASE8 + [IDX['e063_bm25'], IDX['e018_plain_think_qwen']])
rep('8 + bm25 + derive + softshape', BASE8 + [IDX['e063_bm25'], IDX['e060_derive'], IDX['e065_softshape']])
rep('8 + 全部 think 类新候选', BASE8 + [IDX[n] for n in
    ['e063_bm25', 'e060_derive', 'e065_softshape', 'e068_skel_join', 'e018_plain_think_qwen',
     'e062_skeleton_demo', 'e030_online_repair', 'e064_gplan']])

# ---------- 4. greedy pool search (DEV-FITTED upper bound, not a deployable claim) ----------
print('\n=== 4. 贪心池搜索(在 dev 上搜 = 拟合 dev,仅作上界诊断)===')
cur = list(BASE8); curv, curo = ev(cur)
print(f'  起点 8 候选: {100*curv.mean():.2f}')
for step in range(6):
    best = None
    for i in range(21):
        if i in cur: continue
        v, o = ev(cur + [i])
        if best is None or v.mean() > best[0]: best = (v.mean(), i, o)
        v2, o2 = ev([j for j in cur if j != i] + [i]) if False else (None, None)
    for i in list(cur):
        v, o = ev([j for j in cur if j != i])
        if v.mean() > best[0]: best = (v.mean(), -i-1, o)
    if best[0] <= curv.mean() + 1e-9:
        print(f'  第 {step+1} 步:无任何增删能提升,停止'); break
    if best[1] >= 0:
        cur.append(best[1]); act = f'加 {NAMES[best[1]]}'
    else:
        cur.remove(-best[1]-1); act = f'去 {NAMES[-best[1]-1]}'
    curv, curo = ev(cur)
    print(f'  第 {step+1} 步:{act:28s} -> QM-TS {100*curv.mean():.2f}  oracle {curo:.2f}  (n={len(cur)})')
print(f'  最终(拟合 dev 的上界): {100*curv.mean():.2f}  池={[NAMES[i] for i in sorted(cur)]}')
