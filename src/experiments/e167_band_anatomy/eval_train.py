#!/usr/bin/env python3
"""e167:三条非结构化路线 + 答案形状,在 train 镜像上的单链分数与可翻盘带净翻盘(替换宿主);附 e057+形状 作对照。"""
import os, sys
import numpy as np
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import flip_band as F
import anatomy as A
F.VARIANTS = {'e057+形状': ('e160_shape', 'e057首轮池', None)}
for m, host in (('edit', '编辑式'), ('plan2', '两步规划'), ('chainrw', '链式改写v2')):
    if os.path.exists(f'src/runs/e167_shape_{m}/traces.jsonl') and sum(1 for _ in open(f'src/runs/e167_shape_{m}/traces.jsonl')) >= 1233:
        F.VARIANTS[f'{host}+形状'] = (f'e167_shape_{m}', host, None)
keys, OK, SIG, FORM = F.load_train()
print('单链 train 镜像(官方口径):')
for v, (_, host, _) in F.VARIANTS.items():
    a, b = np.mean([OK[(host, k)] for k in keys]), np.mean([OK[(v, k)] for k in keys])
    print(f'  {v:<14} 宿主 {100*a:.2f} → 变体 {100*b:.2f}({100*(b-a):+.2f})')
F.report('train 镜像', keys, OK, SIG, FORM, F.VARIANTS)
# 组合:e057+形状 与各新变体同时替换各自宿主
from itertools import combinations
base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
vs = list(F.VARIANTS)
print('\n组合替换(整体 QM / 相对基准 赢/输):')
for r in (1, 2, 3):
    for combo in combinations(vs, r):
        pool = list(A.NM)
        for v in combo: pool = [v if n == F.VARIANTS[v][1] else n for n in pool]
        nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
        w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
        print(f'  {" + ".join(combo):<50} {100*np.mean(list(nv.values())):.2f}({w}/{l})')
print(f'  基准 {100*np.mean(list(base.values())):.2f}')
