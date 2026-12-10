#!/usr/bin/env python3
"""e171 train:CARRY 行(e057 + 全加形状 + CARRY)对比 e057 + 全加形状 / 原链:单链首轮/追问、CARRY 遵从率、
追问轮"继承决定与 gold 不同"的比例(J5 定义)、替换入池赢/输与 IM。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e171_shape_carry']
import anatomy as A
import flip_band as F
from repair_mirror import rep
from j5 import shape
h = 'e057首轮池'
V = {'全加形状': 'e160_shape', '全加形状+CARRY': sys.argv[1] if len(sys.argv) > 1 else 'e171_carry'}
F.VARIANTS = {v: (rn, h, None) for v, rn in V.items()}
keys, OK, SIG, FORM = F.load_train()
_, META, SQL, _ = A.load('train')
T = lambda k: k[1] == 0
def im(ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)
base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
fk = [k for k in keys if T(k)]; uk = [k for k in keys if not T(k)]
m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks])
S = {h: {k: SQL[(h, k)] for k in keys}}
for v, rn in V.items():
    d = {}
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
    with ProcessPoolExecutor(max_workers=16) as ex:
        S[v] = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
    if 'CARRY' in v and 'carry' in rn:
        carry = [k for k in uk if 'CARRY:' in (d[k].get('response') or '')]
        first = [k for k in fk if 'CARRY:' in (d[k].get('response') or '')]
        print(f'CARRY 遵从:追问轮 {len(carry)}/{len(uk)};首轮误加 {len(first)}/{len(fk)}')
print(f'基准池 QM {100*np.mean(list(base.values())):.2f} IM {im(base):.2f}')
for n in [h] + list(V):
    bad = Counter(); wrong = 0
    for k in uk:
        p = (k[0], k[1] - 1)
        gs, gp, ps, pp = shape(META[k]['gold']), shape(META[p]['gold']), shape(S[n][k]), shape(S[n][p])
        if None in (gs, gp, ps, pp) or OK[(n, k)]: continue
        wrong += 1; b = [dim for dim in gs if (gs[dim] == gp[dim]) != (ps[dim] == pp[dim])]
        for dim in b: bad[dim] += 1
        bad['任一'] += bool(b)
    line = f'  {n:<14} 单链 {m(n, keys):.2f}(首轮 {m(n, fk):.2f} / 追问 {m(n, uk):.2f});追问错轮 {wrong},其中继承决定错 {bad["任一"]}(列 {bad["列"]} 分组 {bad["分组"]} 排序 {bad["排序条数"]} 形式 {bad["形式"]})'
    if n != h:
        pool = [n if x == h else x for x in A.NM]
        nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
        w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
        line += f'\n  {"":<14} 入池 QM {100*np.mean(list(nv.values())):.2f}({w}/{l}) IM {im(nv):.2f}'
    print(line)
