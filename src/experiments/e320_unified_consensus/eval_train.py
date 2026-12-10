#!/usr/bin/env python3
"""e320 train 镜像(复刻栈不剪枝无路由,自造测试库判对):六格 —— 不同步/同步 × 带门控/去门控 + 统一共识 full / sql。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S, ES = P.S, P.ES
nr = lambda T: np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
CH = list(S.CH['train']); NG = list(CH); NG[5] = 'e318t_a7ng'
L = lambda runs, tag: ES.label(S.prepare('train', runs=runs, tag=tag))
cells = {'不同步·带门控': L(CH, 'e316n'), '同步·带门控': L(['e247t5_' + c for c in CH], None),
         '不同步·去门控': L(NG, 'e319tnng'), '同步·去门控': L(['e319ts_ng_' + c for c in NG], 'e319tsng'),
         '统一 full': L(['e320ts_f_' + c for c in NG], 'e320tsf'), '统一 sql': L(['e320ts_s_' + c for c in NG], 'e320tss')}
T0 = cells['不同步·带门控']; q = {k: nr(T) for k, T in cells.items()}; base = q['不同步·带门控']; s2 = q['同步·带门控']
for k, v in q.items():
    m = P.metr(T0, v); w = P.wl(T0, base, v); w2 = P.wl(T0, s2, v)
    print(f'train 镜像 {k:<10} QM {m["QM"]:.2f} IM {m["IM"]:.2f} 追问 {m["FU"]:.2f} | 对 不同步·带门控 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]} | 对 同步·带门控 段 {w2[2]}/{w2[3]}', flush=True)
