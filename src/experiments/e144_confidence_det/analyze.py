#!/usr/bin/env python3
"""e144:确定性引擎下,模型置信度(中性提示 teacher-forcing 的平均对数概率)能否用于选择。
重点测"剔掉置信度最低的候选再投票"(用户提案),以及置信度加权投票;收空层,离线。"""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
D = 'src/experiments/e144_confidence_det'
SC = json.load(open(f'{D}/scores.json'))
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = ['e139_e055fp', 'e139_plan2', 'e139_edit', 'e138a_full_hist', 'e139_e005', 'e139_e007', 'e141_chainrw_rwdemos', 'e137_bi_compedit']
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
S = lambda k, t: SC.get(f'det|{t}|{k}')
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    return a, (tuple(sorted(map(tuple, e.rows), key=repr)), len(e.columns))
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in POOL for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])]
def vote(t, pool, w=None):
    g = defaultdict(float); mem = defaultdict(list)
    for k in pool:
        s = SIG(k, t)
        if s is None: continue
        g[s] += (w(k) if w else 1.0); mem[s].append(k)
    if not g: return pool[0]
    top = max(g, key=lambda s: (g[s], -min(pool.index(k) for k in mem[s])))
    return min(mem[top], key=pool.index)
mlp = lambda k, t: (S(k, t) or (0, -99))[1]
res = Counter(); fired = Counter()
for t in range(N):
    base = vote(t, POOL); res['数票'] += ts(base, t)
    ranked = sorted([k for k in POOL if S(k, t)], key=lambda k: mlp(k, t))
    for m in (1, 2, 3):
        keep = [k for k in POOL if k not in ranked[:m]]
        p = vote(t, keep); res[f'剔掉置信度最低的 {m} 条再投票'] += ts(p, t)
        fired[m] += p != base
    import math
    p = vote(t, POOL, w=lambda k: math.exp(mlp(k, t))); res['按 exp(平均对数概率) 加权投票'] += ts(p, t)
    p = vote(t, POOL, w=lambda k: 1 + 0.5 * (ranked.index(k) / max(len(ranked) - 1, 1)) if k in ranked else 1)
    res['按置信度排名轻加权(1~1.5)'] += ts(p, t)
b = res['数票']
print(f'{"方案":<30}{"QM-TS(收空层)":>14}{"Δ":>8}{"改变轮数":>9}')
for k, v in res.items():
    ch = fired[int(k.split()[1])] if k.startswith('剔掉') else ''
    print(f'{k:<32}{100*v/N:>12.2f}{100*(v-b)/N:>+8.2f}{str(ch):>9}')
# 区分度(同票数时)
A = [0, 0]
for t in range(N):
    g = defaultdict(list)
    for k in POOL:
        if SIG(k, t) is not None and S(k, t): g[SIG(k, t)].append(k)
    cl = list(g.values())
    for a in cl:
        for b_ in cl:
            if a is b_ or len(a) != len(b_): continue
            if ts(a[0], t) and not ts(b_[0], t):
                A[0] += (max(mlp(k, t) for k in a) > max(mlp(k, t) for k in b_)) + 0.5 * (max(mlp(k, t) for k in a) == max(mlp(k, t) for k in b_)); A[1] += 1
print(f'\n票数相同时,平均对数概率把对的簇排在错的簇前面的概率(AUC):{A[0]/max(A[1],1):.3f}({A[1]} 对)')
# 最差候选是否真的更常错
worst = Counter(); rest = Counter()
for t in range(N):
    ranked = sorted([k for k in POOL if S(k, t)], key=lambda k: mlp(k, t))
    if not ranked: continue
    worst['n'] += 1; worst['ok'] += ts(ranked[0], t)
    for k in ranked[1:]: rest['n'] += 1; rest['ok'] += ts(k, t)
print(f'每轮置信度最低的那条候选正确率 {100*worst["ok"]/worst["n"]:.1f}%,其余候选 {100*rest["ok"]/rest["n"]:.1f}%')
