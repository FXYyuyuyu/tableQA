#!/usr/bin/env python3
"""e190 train 门:A7fb vs A7 单链 / 首轮 / 追问 / 上一轮错后恢复;e170 train 池中替换编辑式(或 e055)的简化数票 QM / IM。"""
import os, sys
import numpy as np
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
F.VARIANTS = {'O·e170槽': ('e170_shapefirst_vhfollow', 'e057首轮池', None), 'A7': ('e179_opfirst_a7', 'e057首轮池', None),
              'A7fb': ('e190_a7fb', 'e057首轮池', None)}
keys, OK, SIG, FORM = F.load_train()
base = ['O·e170槽' if n == 'e057首轮池' else n for n in A.NM]
uk = [k for k in keys if k[1] > 0]; fk = [k for k in keys if k[1] == 0]
m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks])
for n in ('A7', 'A7fb', '编辑式', 'e055首轮池'):
    w = [k for k in uk if not OK[(n, (k[0], k[1] - 1))]]; r = [k for k in uk if OK[(n, (k[0], k[1] - 1))]]
    print(f'{n:<10} 单链 {m(n, keys):.2f} 首轮 {m(n, fk):.2f} 追问 {m(n, uk):.2f} 上一轮错后 {m(n, w):.1f}(n={len(w)}) 对后 {m(n, r):.1f}')
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
def vote(pool, k):
    g = defaultdict(list)
    for n in pool:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    if not g: return OK[(pool[0], k)]
    b = max(g, key=lambda s: (len(g[s]), -min(pool.index(x) for x in g[s])))
    return OK[(max(g[b], key=lambda x: (FORM[(x, k)], -pool.index(x))), k)]
def score(pool):
    v = {k: vote(pool, k) for k in keys}
    return 100 * np.mean(list(v.values())), 100 * np.mean([all(v[k] for k in ks) for ks in D.values()]), v
q0, i0, v0 = score(base)
print(f'e170 池 QM {q0:.2f} / IM {i0:.2f}')
for new in ('A7', 'A7fb'):
    for old in ('编辑式', 'e055首轮池'):
        p = [new if n == old else n for n in base]; q, i, v = score(p)
        print(f'  {new} 替换 {old:<6}:QM {q:.2f}({q-q0:+.2f}) IM {i:.2f}({i-i0:+.2f});赢 {sum(v[k] and not v0[k] for k in keys)} / 输 {sum(v0[k] and not v[k] for k in keys)}')
