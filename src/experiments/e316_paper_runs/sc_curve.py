#!/usr/bin/env python3
"""e316 P1:SC@k 曲线(复刻栈 sel.select,不剪枝、无路由、dev 官方 TS)—— 由 SC@8 独立运行取 k 条链的全部子集(C(8,k) 个)求平均,
对照我方不同步池(无路由)与其子集:k 条程式链的全部子集平均。输出 token 对齐点:我方池 ≈2507 token/轮 ≈ SC@3–4(cost_frozen.log)。"""
import itertools, os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S = P.S
EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'


def curve(T, name):
    print(f'== {name}', flush=True); out = []
    for k in range(1, 9):
        qm, im = [], []
        for keep in itertools.combinations(range(8), k):
            Tk = P.variant(T, drop=tuple(j for j in range(8) if j not in keep)); q = P.pick(Tk); m = P.metr(Tk, q)
            qm.append(m['QM']); im.append(m['IM'])
        out.append((k, np.mean(qm), np.mean(im), np.min(qm), np.max(qm)))
        print(f'  k={k}  子集数 {len(qm):>2}  QM 均值 {np.mean(qm):.2f}(范围 {np.min(qm):.2f}–{np.max(qm):.2f})  IM 均值 {np.mean(im):.2f}', flush=True)
    return out


SC = [f'e316sc_s{k}' for k in range(8)]
curve(S.prepare('dev', EMPTY, runs=SC, tag='e316sci'), 'SC@k(槽 0 配置采样 8 条独立轨迹)')
curve(S.prepare('dev', EMPTY, runs=P.runs('dev', False), tag='e316nsnr'), '我方程式池(不同步)k 条子集')
