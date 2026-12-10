#!/usr/bin/env python3
"""候选数量 → 指标:全部 255 个子集的穷举。

问题:候选是不是越多越好?若不是,峰值在哪、由什么决定(平均强度 vs 多样性)?
口径:SParC dev 全量 1203 轮,单一 Qwen3-8B,免训练,pred-history。
选择规则 = 部署版(收空签名 ((),列名) + 最大簇 + 簇内列名多数票 + 形式规则),
   与 empty_sig.py 的 mode 'C' 逐字一致,只是把 range(8) 换成任意子集。
指标 = 逐候选缓存的官方 test-suite 正确性(与 pred.sql 走官方评测器等价)。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
OUT = 'src/experiments/e081_contrastive'
NAMES = [c['name'] for c in R[0]['cands']]
SHORT = {'e055_retr_k6': '检索k6', 'e054_retrieval': '检索k4', 'e056_retr_k8': '检索k8',
         'e057_retr_embed': '检索k6-向量', 'e005_full_qwen': '无think-结构化',
         'e007_mult_qwen': '无think-多重性', 'e020_think_iso_retrieval': '检索k2-同构',
         'NL_only': '仅问句历史'}
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (tuple(sorted(e.rows)), len(e.columns), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def sig(e):
    rows, ncol, cols = e
    return (rows, ncol) if rows else ((), cols)


print('预执行全部候选…', flush=True)
for r in R:
    for c in r['cands']:
        ex_of(c['sql'], r['db_id'])
print(f'  唯一 (库,SQL) 组合 {len(_EX)}', flush=True)

# 逐轮预计算:签名、列名、形式分 —— 之后 255 个子集只做纯 numpy 组合
SIG, COL, FRM, TS = [], [], [], []
for r in R:
    db = r['db_id']
    ss, cc, ff, tt = [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(None if e is None else sig(e))
        cc.append(None if e is None else e[2])
        ff.append(float(SIGN @ form(c['sql'])))
        tt.append(bool(c['ts']))
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt)
TSA = np.array(TS)                                   # 1203 × 8
DLG = np.array([int(r['dialog_id']) for r in R])


def pick(t, idxs):
    """部署选择规则,限定在 idxs 这个候选子集内。返回被选中的候选下标。"""
    g = defaultdict(list)
    for i in idxs:
        if SIG[t][i] is not None:
            g[SIG[t][i]].append(i)
    if not g:
        return idxs[0]                                # 全部执行报错 → 回退主候选(子集内序最前)
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2:
        return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else:
        lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def im(ok):
    """IM = 逐对话全轮正确率。"""
    d = defaultdict(list)
    for v, g in zip(ok, DLG):
        d[g].append(v)
    return float(np.mean([all(v) for v in d.values()]))


def evaluate(idxs):
    ok = np.array([TS[t][pick(t, idxs)] for t in range(len(R))])
    orc = TSA[:, list(idxs)].any(1)
    return dict(qm=100 * ok.mean(), im=100 * im(ok), oracle=100 * orc.mean(),
                oracle_im=100 * im(orc), ok=ok)


# ---------- 全部 255 个子集 ----------
rows = []
for k in range(1, 9):
    for idxs in itertools.combinations(range(8), k):
        m = evaluate(list(idxs))
        sub = TSA[:, list(idxs)]
        # 多样性:两两"错误一致率" = 两个候选同时错的轮 / 至少一个错的轮
        pairs = []
        for a, b in itertools.combinations(range(k), 2):
            x, y = sub[:, a], sub[:, b]
            bad = (~x) | (~y)
            pairs.append(((~x) & (~y)).sum() / max(bad.sum(), 1))
        rows.append(dict(k=k, idxs=list(idxs), qm=m['qm'], im=m['im'],
                         oracle=m['oracle'], oracle_im=m['oracle_im'],
                         mean_strength=100 * sub.mean(),
                         err_agree=100 * float(np.mean(pairs)) if pairs else float('nan')))
    print(f'  k={k} 完成({sum(1 for r_ in rows if r_["k"]==k)} 个子集)', flush=True)

json.dump(rows, open(f'{OUT}/pool_size.json', 'w'), ensure_ascii=False)

full = [r_ for r_ in rows if r_['k'] == 8][0]
print(f"\n=== 全 8 候选(部署基线)QM-TS {full['qm']:.2f}  IM-TS {full['im']:.2f}  "
      f"oracle {full['oracle']:.2f} ===")

print('\n=== 每个规模:QM-TS 的最优/均值/最差 ===')
print(f"{'k':>2} {'最优':>7} {'均值':>7} {'最差':>7} {'标准差':>7} {'oracle均值':>10} {'子集数':>6}")
for k in range(1, 9):
    v = np.array([r_['qm'] for r_ in rows if r_['k'] == k])
    o = np.array([r_['oracle'] for r_ in rows if r_['k'] == k])
    print(f'{k:>2} {v.max():>7.2f} {v.mean():>7.2f} {v.min():>7.2f} {v.std():>7.2f} {o.mean():>10.2f} {len(v):>6}')

print('\n=== 按单候选强度贪心加入(强→弱)===')
solo = sorted(range(8), key=lambda i: -100 * TSA[:, i].mean())
print('  单候选排序:', ' > '.join(f'{SHORT[NAMES[i]]} {100*TSA[:,i].mean():.2f}' for i in solo))
greedy = []
for k in range(1, 9):
    m = evaluate(solo[:k])
    greedy.append(dict(k=k, qm=m['qm'], im=m['im'], oracle=m['oracle']))
    print(f"  k={k}  QM-TS {m['qm']:>6.2f}   IM-TS {m['im']:>6.2f}   oracle {m['oracle']:>6.2f}   "
          f"+{SHORT[NAMES[solo[k-1]]]}")

print('\n=== 留一(从全 8 中去掉一个)===')
for i in range(8):
    rest = [j for j in range(8) if j != i]
    m = evaluate(rest)
    uniq = int((TSA[:, i] & ~TSA[:, rest].any(1)).sum())
    print(f'  去掉 {SHORT[NAMES[i]]:<12} QM-TS {m["qm"]:>6.2f} ({m["qm"]-full["qm"]:+.2f})  '
          f'oracle {m["oracle"]:>6.2f} ({m["oracle"]-full["oracle"]:+.2f})  '
          f'仅它答对 {uniq:>3} 轮')

print('\n=== 固定规模下:平均强度 vs 多样性,谁更能解释得分 ===')
for k in (3, 4, 5, 6):
    sel = [r_ for r_ in rows if r_['k'] == k]
    q = np.array([r_['qm'] for r_ in sel])
    s = np.array([r_['mean_strength'] for r_ in sel])
    e = np.array([r_['err_agree'] for r_ in sel])
    print(f'  k={k}  corr(QM, 平均强度) {np.corrcoef(q, s)[0,1]:+.3f}   '
          f'corr(QM, 错误一致率) {np.corrcoef(q, e)[0,1]:+.3f}')
print('\n写出 pool_size.json')
