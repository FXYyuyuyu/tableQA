#!/usr/bin/env python3
"""e319 B(train 镜像,复刻栈不剪枝无路由,自造测试库判对):去 A7 门控后同步能否吃掉门控收益 —— 四格。"""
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
         '不同步·去门控': L(NG, 'e319tnng'), '同步·去门控': L(['e319ts_ng_' + c for c in NG], 'e319tsng')}
q = {k: nr(T) for k, T in cells.items()}; T0 = cells['不同步·带门控']; base = q['不同步·带门控']
for k, v in q.items():
    m = P.metr(T0, v); w = P.wl(T0, base, v)
    print(f'train 镜像 {k:<8} QM {m["QM"]:.2f} IM {m["IM"]:.2f} 追问 {m["FU"]:.2f} | 对 不同步·带门控 轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}', flush=True)
