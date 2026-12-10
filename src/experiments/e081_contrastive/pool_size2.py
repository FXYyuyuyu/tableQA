#!/usr/bin/env python3
"""候选数量 → 指标(扩展到 21 个候选池):曲线到底在哪里掉头?

cache21.jsonl 的前 8 个候选 = 当前部署池,另外 13 个是历史上试过的其它配置。
三条曲线:
  (a) 随机子集       —— "随便再加一个候选"的真实期望
  (b) 按单候选强度贪心 —— "总是加最强的那个"
  (c) 逐步最优贪心    —— dev 上的乐观包络(会过拟合,仅作上界参考)
选择规则与部署一致(收空签名 + 最大簇 + 列名多数票 + 形式规则)。
"""
import json, os, re, sys, itertools, random
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache21.jsonl', encoding='utf-8')]
OUT = 'src/experiments/e081_contrastive'
NAMES = [c['name'] for c in R[0]['cands']]
NC = len(NAMES)
DEPLOY = list(range(8))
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


print(f'预执行 {len(R)} 轮 × {NC} 候选…', flush=True)
SIG, COL, FRM, TS = [], [], [], []
for r in R:
    db = r['db_id']
    ss, cc, ff, tt = [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
        cc.append(None if e is None else e[2])
        ff.append(float(SIGN @ form(c['sql'])))
        tt.append(bool(c['ts']))
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt)
print(f'  唯一 (库,SQL) 组合 {len(_EX)}', flush=True)
TSA = np.array(TS)
DLG = np.array([int(r['dialog_id']) for r in R])
NT = len(R)


def pick(t, idxs):
    g = defaultdict(list)
    for i in idxs:
        if SIG[t][i] is not None:
            g[SIG[t][i]].append(i)
    if not g:
        return idxs[0]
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
    d = defaultdict(list)
    for v, g in zip(ok, DLG):
        d[g].append(v)
    return float(np.mean([all(v) for v in d.values()]))


def qm_im(idxs):
    ok = np.array([TS[t][pick(t, idxs)] for t in range(NT)])
    return 100 * ok.mean(), 100 * im(ok)


solo = {i: 100 * TSA[:, i].mean() for i in range(NC)}
base_qm, base_im = qm_im(DEPLOY)
print(f'\n=== 部署池(前 8)QM-TS {base_qm:.2f}  IM-TS {base_im:.2f}  '
      f'oracle {100*TSA[:,DEPLOY].any(1).mean():.2f} ===')

# ---------- 1. 部署池 + 第 9 个候选:13 种可能 ----------
print('\n=== 部署池 + 第 9 个候选(13 种全测)===')
print(f"{'第9候选':<28}{'单候选TS':>9}{'QM-TS':>9}{'Δ':>8}{'oracle':>9}{'Δorc':>8}")
ninth = []
for i in range(8, NC):
    q, _ = qm_im(DEPLOY + [i])
    o = 100 * TSA[:, DEPLOY + [i]].any(1).mean()
    ninth.append((NAMES[i], solo[i], q, q - base_qm, o))
    print(f'{NAMES[i]:<28}{solo[i]:>9.2f}{q:>9.2f}{q-base_qm:>+8.2f}{o:>9.2f}'
          f'{o-100*TSA[:,DEPLOY].any(1).mean():>+8.2f}')
best9 = max(ninth, key=lambda x: x[2])
print(f'\n  最好的第 9 个候选:{best9[0]}  QM-TS {best9[2]:.2f} ({best9[3]:+.2f})')
print(f'  13 个候选中使 QM-TS 上升的:{sum(1 for x in ninth if x[3] > 0)} 个')

# ---------- 2. 三条曲线 ----------
rng = random.Random(0)
NS = 200
curves = {'random_mean': [], 'random_std': [], 'random_max': [],
          'strength': [], 'greedy': [], 'oracle_random': []}
order_strength = sorted(range(NC), key=lambda i: -solo[i])
print('\n=== 三条曲线(k = 1..21)===', flush=True)
print(f"{'k':>3}{'随机均值':>10}{'随机±σ':>9}{'强度贪心':>10}{'最优贪心':>10}{'随机oracle':>11}")
greedy_set = []
for k in range(1, NC + 1):
    # (a) 随机子集
    qs, os_ = [], []
    seen = set()
    for _ in range(NS):
        s = tuple(sorted(rng.sample(range(NC), k)))
        if s in seen and k not in (1, NC):
            continue
        seen.add(s)
        qs.append(qm_im(list(s))[0])
        os_.append(100 * TSA[:, list(s)].any(1).mean())
    qs = np.array(qs)
    curves['random_mean'].append(float(qs.mean()))
    curves['random_std'].append(float(qs.std()))
    curves['random_max'].append(float(qs.max()))
    curves['oracle_random'].append(float(np.mean(os_)))
    # (b) 强度贪心
    curves['strength'].append(qm_im(order_strength[:k])[0])
    # (c) 逐步最优贪心
    cand = [i for i in range(NC) if i not in greedy_set]
    best = max(cand, key=lambda i: qm_im(greedy_set + [i])[0])
    greedy_set.append(best)
    curves['greedy'].append(qm_im(greedy_set)[0])
    print(f'{k:>3}{curves["random_mean"][-1]:>10.2f}{curves["random_std"][-1]:>9.2f}'
          f'{curves["strength"][-1]:>10.2f}{curves["greedy"][-1]:>10.2f}'
          f'{curves["oracle_random"][-1]:>11.2f}', flush=True)

am = int(np.argmax(curves['random_mean'])) + 1
asg = int(np.argmax(curves['strength'])) + 1
ag = int(np.argmax(curves['greedy'])) + 1
print(f'\n  随机子集均值峰值 k={am} ({max(curves["random_mean"]):.2f}),'
      f'k=21 时 {curves["random_mean"][-1]:.2f}')
print(f'  强度贪心峰值 k={asg} ({max(curves["strength"]):.2f}),k=21 时 {curves["strength"][-1]:.2f}')
print(f'  最优贪心峰值 k={ag} ({max(curves["greedy"]):.2f}),k=21 时 {curves["greedy"][-1]:.2f}')
print(f'  最优贪心的加入顺序:{[NAMES[i] for i in greedy_set]}')

json.dump(dict(curves=curves, names=NAMES, solo=solo, deploy_qm=base_qm, deploy_im=base_im,
               ninth=ninth, greedy_order=[NAMES[i] for i in greedy_set]),
          open(f'{OUT}/pool_size2.json', 'w'), ensure_ascii=False)
print('\n写出 pool_size2.json')
