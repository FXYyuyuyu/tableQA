"""e126 离线估计:每条路线"自己的上一轮" vs "池选中的上一轮"对错的交叉表(当前环境 8 条本地路线)。"""
import json, sys, os
from collections import defaultdict
import numpy as np
sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e126_consensus_history')
from poolsel import select

CH = ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local',
      'e121b_e020_local', 'e121e_nl_local', 'e121c_e005_local', 'e121d_e007_local']
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
D = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
N = len(R)
SQL = [[D[c]['sql'][str(q)] for c in CH] for q in range(N)]
TS = np.array([[int(D[c]['ts'][str(q)]) for c in CH] for q in range(N)])
pick = np.zeros(N, int)
for q in range(N):
    pick[q], _ = select(SQL[q], R[q]['db_id'])
P = TS[np.arange(N), pick]
print(f'池(收空版 A 口径)QM-TS {100*P.mean():.2f};oracle {100*TS.max(1).mean():.2f}')
first = np.array([r['turn_id'] == 0 for r in R])
print(f'  首轮 {100*P[first].mean():.2f} / 追问 {100*P[~first].mean():.2f}')
byd = defaultdict(list)
for q, r in enumerate(R): byd[r['dialog_id']].append(q)
prev = {}
allp = {}
for d, v in byd.items():
    v.sort(key=lambda q: R[q]['turn_id'])
    for i, q in enumerate(v):
        if i: prev[q] = v[i-1]; allp[q] = v[:i]
fq = sorted(prev)
print(f'追问轮 {len(fq)}')
tot = defaultdict(lambda: [0, 0])
for ci, c in enumerate(CH):
    tab = defaultdict(lambda: [0, 0])
    for q in fq:
        own = all(TS[p, ci] for p in allp[q]); pool = all(P[p] for p in allp[q])
        tab[(own, pool)][0] += 1; tab[(own, pool)][1] += TS[q, ci]
        tot[(own, pool)][0] += 1; tot[(own, pool)][1] += TS[q, ci]
    acc = lambda k: 100 * tab[k][1] / max(1, tab[k][0])
    print(f'{c:20s} 单链 {100*TS[:,ci].mean():.2f} 追问 {100*TS[~first,ci].mean():.2f} | '
          f'己对池对 {tab[(1,1)][0]:4d} {acc((1,1)):.1f} | 己错池对 {tab[(0,1)][0]:4d} {acc((0,1)):.1f} | '
          f'己对池错 {tab[(1,0)][0]:4d} {acc((1,0)):.1f} | 己错池错 {tab[(0,0)][0]:4d} {acc((0,0)):.1f}')
print('合计(全部历史轮均正确口径):', {k: (v[0], round(100*v[1]/v[0], 1)) for k, v in tot.items()})
np.save('src/experiments/e126_consensus_history/pool_offline.npy', np.stack([pick, P]))
