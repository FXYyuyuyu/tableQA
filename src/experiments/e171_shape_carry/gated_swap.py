#!/usr/bin/env python3
"""用户第 1 点转成机制:槽内门控替换——同一槽两次运行(原链 / 变体),只在"投票可能失效"的轮(基准池:票差 ≤1 或 票差大·胜出簇阵营 ≤2)
用变体答案,其余轮保留原链答案。train 设计,dev 对照(dev 只看简化数票,放行需完整栈)。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e168_pandas_ref', 'src/experiments/e163_first_error']
import anatomy as A
import flip_band as F
import ref as RF
bm = RF.bloc_map()
h = 'e057首轮池'
TR = {'全加形状': 'e160_shape', '首轮取值+追问形状': 'e161_split', '首轮形状+追问取值': 'e170_shapefirst_vhfollow', '只追问形状': 'e170b_shapefollow'}
DV = {'全加形状': 'e160d_shape', '首轮形状+追问取值': 'e170d_shapefirst_vhfollow', '只追问形状': 'e170bd_shapefollow'}


def gate(keys, SIG):
    G = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if len(g) < 2: continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        cnt = sorted((len(v) for v in g.values()), reverse=True)
        if cnt[0] - cnt[1] <= 1 or len({bm[n] for n in g[best]}) <= 2: G[k] = True
    return G


def im(keys, ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)


for split in ('train', 'dev'):
    if split == 'train':
        F.VARIANTS = {v: (rn, h, None) for v, rn in TR.items()}; keys, OK, SIG, FORM = F.load_train(); vs = list(TR)
    else:
        F.VARIANTS = {v: ('x', h, rn) for v, rn in DV.items()}; keys, OK, SIG, FORM, av = F.load_dev(); vs = list(av)
    G = gate(keys, SIG)
    base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
    print(f'\n######## {split}:门控轮 {len(G)};基准 QM {100*np.mean(list(base.values())):.2f} IM {im(keys, base):.2f}')
    for v in vs:
        for mode in ('整条替换', '门控替换'):
            name = f'{v}·{mode}'
            for k in keys:
                use = mode == '整条替换' or k in G
                for D_ in (OK, SIG, FORM): D_[(name, k)] = D_[(v if use else h, k)]
            pool = [name if n == h else n for n in A.NM]
            nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
            w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
            print(f'  {name:<22} QM {100*np.mean(list(nv.values())):.2f}({w}/{l})  IM {im(keys, nv):.2f}')
