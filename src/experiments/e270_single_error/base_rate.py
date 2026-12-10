#!/usr/bin/env python3
"""e270 主线 J5(零 GPU):"只错一轮"的对话 —— 修好那一轮即整段全对。两划分用同一口径(8 链简化数票:结果签名多数 + 最小槽号代表)。
报:只错一轮的对话数(首轮 / 追问)、那一轮池里有无正解、正解票数 vs 胜出票数(票差分层)、胜出票数分布、错误成分(相对 gold);
以及"可观察信号"在这些轮与全部轮上的分布:胜出票数、该段此前各轮的胜出票数下限(此前是否都高票)。用法:base_rate.py train|dev"""
import json, os, sys
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
SP = sys.argv[1]
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e163_first_error', 'src/experiments/e248_ops_check']
sys.argv = sys.argv[:1] + [SP]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR, opdiff as O
CH = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
      'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SP]
PRE = {'train': 'e247t5_', 'dev': 'e241_'}[SP]


def jtrain(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def jdev(a):
    from first_error import ts
    return bool(ts(a))


T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{PRE}{c}/traces.jsonl'))} for c in CH]
keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); G = {k: (T[0][k]['gold'], T[0][k]['db_id']) for k in keys}
allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in T for k in keys})
with ProcessPoolExecutor(20) as ex: R = dict(zip(allq, ex.map(jtrain if SP == 'train' else jdev, allq, chunksize=16)))
ok = [{k: R[(t[k]['pred_sql'] or '', *G[k])] for k in keys} for t in T]
info = {}
for k in keys:
    grp = defaultdict(list)
    for i, t in enumerate(T):
        s = SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: info[k] = dict(ok=ok[0][k], win=0, cor=0, rep=0); continue
    order = sorted(grp, key=lambda s: (len(grp[s]), -min(grp[s])), reverse=True); w = order[0]
    cor = max((len(grp[s]) for s in grp if any(ok[i][k] for i in grp[s])), default=0)
    info[k] = dict(ok=ok[min(grp[w])][k], win=len(grp[w]), cor=cor, rep=min(grp[w]))
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
nd = len(D); full = [d for d in D if all(info[k]['ok'] for k in D[d])]
one = {d: [k for k in D[d] if not info[k]['ok']][0] for d in D if sum(not info[k]['ok'] for k in D[d]) == 1}
print(f'{SP}:{nd} 段,简化数票整段全对 {len(full)}({100*len(full)/nd:.2f}%);只错一轮 {len(one)} 段(错在首轮 {sum(k[1]==0 for k in one.values())})')
c = Counter(); comp = Counter()
for d, k in one.items():
    i = info[k]; band = '池无正解' if i['cor'] == 0 else ('正解票 ≥ 胜出(代表挑错)' if i['cor'] >= i['win'] else f'正解少 {i["win"]-i["cor"]} 票')
    c[band] += 1; c[f'胜出 {i["win"]} 票'] += 1
    prev = [info[x]['win'] for x in D[d] if x[1] < k[1]]
    c['此前各轮都 ≥6 票' if prev and min(prev) >= 6 else ('首轮' if not prev else '此前有轮 ≤5 票')] += 1
    L = O.diff(O.comp(G[k][0]), O.comp(T[i['rep']][k]['pred_sql'] or '')) or {'?'}
    comp['只差投影' if L <= {'S', 'A', 'SAME'} else '+'.join(sorted(L))] += 1
for key in ['池无正解', '正解票 ≥ 胜出(代表挑错)', '正解少 1 票', '正解少 2 票', '正解少 3 票', '正解少 4 票', '正解少 5 票', '正解少 6 票', '正解少 7 票']:
    if c[key]: print(f'  {key}: {c[key]}')
print('  胜出票数分布:', ', '.join(f'{v}票 {c[f"胜出 {v} 票"]}' for v in range(1, 9) if c[f'胜出 {v} 票']))
print('  此前各轮:', {x: c[x] for x in ('首轮', '此前各轮都 ≥6 票', '此前有轮 ≤5 票')})
print('  错误成分(胜出代表 vs gold):', dict(comp.most_common(10)))
# 全部轮的基率:胜出票数 → 数票正确率
acc = defaultdict(lambda: [0, 0])
for k in keys: a = acc[info[k]['win']]; a[0] += info[k]['ok']; a[1] += 1
print('  全部轮 胜出票数 → 数票正确率:', ', '.join(f'{v}票 {100*a/n:.0f}%(n={n})' for v, (a, n) in sorted(acc.items())))
json.dump({'one': {d: list(k) for d, k in one.items()}, 'info': {f'{k[0]}|{k[1]}': v for k, v in info.items()}}, open(f'src/experiments/e270_single_error/info_{SP}.json', 'w'))
