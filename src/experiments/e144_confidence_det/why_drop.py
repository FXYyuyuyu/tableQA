#!/usr/bin/env python3
"""e144-b:每轮剔掉置信度最低的一条再投票,为什么不涨 —— 按"被剔的那条是什么角色"拆开。"""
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
mlp = lambda k, t: (SC.get(f'det|{t}|{k}') or (0, -99))[1]
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    return a, (tuple(sorted(map(tuple, e.rows), key=repr)), len(e.columns))
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in POOL for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])]
def winner(t, pool):
    g = defaultdict(list)
    for k in pool:
        if SIG(k, t) is not None: g[SIG(k, t)].append(k)
    if not g: return None, pool[0]
    s = max(g, key=lambda s: (len(g[s]), -min(pool.index(k) for k in g[s])))
    return s, min(g[s], key=pool.index)
role = Counter(); flip = Counter()
for t in range(N):
    s0, k0 = winner(t, POOL)
    worst = min(POOL, key=lambda k: mlp(k, t))
    keep = [k for k in POOL if k != worst]
    s1, k1 = winner(t, keep)
    in_win = SIG(worst, t) == s0 and s0 is not None
    role[('被剔者 ' + ('对' if ts(worst, t) else '错') + ' · ' + ('在胜出簇里' if in_win else '不在胜出簇里'))] += 1
    if s1 != s0:
        flip[('胜出簇变了:' + ('原对' if ts(k0, t) else '原错') + '→' + ('现对' if ts(k1, t) else '现错'))] += 1
    elif k1 != k0:
        flip['胜出簇没变,只换了代表:' + ('原对' if ts(k0, t) else '原错') + '→' + ('现对' if ts(k1, t) else '现错')] += 1
print('每轮置信度最低的那条候选,扮演的角色:')
for k, v in sorted(role.items()): print(f'  {k:<24} {v:>4} 轮')
print('\n剔掉它之后,提交结果的变化:')
for k, v in sorted(flip.items()): print(f'  {k:<32} {v:>4} 轮')
w = sum(v for k, v in flip.items() if '原错→现对' in k); l = sum(v for k, v in flip.items() if '原对→现错' in k)
print(f'\n净效应:赢 {w} / 输 {l}  ⇒ {100*(w-l)/N:+.2f}pp')
