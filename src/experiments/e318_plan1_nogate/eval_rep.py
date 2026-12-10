#!/usr/bin/env python3
"""e318 复刻栈评估(不剪枝,无路由):train 镜像 新配置 同步 / 不同步 对 冻结(e247t5 / 原独立运行);三处单链 plan2 一次调用 vs 两次调用(QM / 首轮 / 追问)。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S, ES = P.S, P.ES
EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
nr = lambda T: np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
CH = list(S.CH['train']); NEW = list(CH); NEW[0], NEW[1], NEW[5] = 'e312t_p0', 'e318t_plan1', 'e318t_a7ng'
L = lambda runs, tag: ES.label(S.prepare('train', runs=runs, tag=tag))
T0n, T0s = L(CH, 'e316n'), L(['e247t5_' + c for c in CH], None)
T1n, T1s = L(NEW, 'e318tn'), L(['e318ts_' + c for c in NEW], 'e318ts')
q = {k: nr(T) for k, T in (('冻结 不同步', T0n), ('冻结 同步', T0s), ('新 不同步', T1n), ('新 同步', T1s))}
for k, v in q.items():
    m = P.metr(T0n, v); print(f'train 镜像 {k:<8} QM {m["QM"]:.2f} IM {m["IM"]:.2f} 首轮 {m["T1"]:.2f} 追问 {m["FU"]:.2f}', flush=True)
w = P.wl(T0n, q['冻结 同步'], q['新 同步']); print(f'  新 同步 对 冻结 同步:轮 {w[0]}/{w[1]},整段 {w[2]}/{w[3]}', flush=True)
w = P.wl(T0n, q['新 不同步'], q['新 同步']); print(f'  新配置 同步 对 不同步:轮 {w[0]}/{w[1]},整段 {w[2]}/{w[3]}', flush=True)
print('单链 plan2:一次调用 vs 两次调用(复刻栈判对,R1/R2/R4 修复后)', flush=True)
for lab, a, b, tr in (('train', 'e318t_plan1', 'e147_plan2', True), ('SParC dev', 'e318d_plan1', 'e316r_e139_plan2', False), ('CoSQL', 'e318c_plan1', 'e316c_plan2', False)):
    def one(r):
        runs = [r] * 8
        T = ES.label(S.prepare('train', runs=runs, tag=f'e318one_{r}')) if tr else S.prepare('dev', EMPTY, runs=runs, tag=f'e318one_{r}')
        ok = P.okm(T)[:, 0]; tid = np.array([t['tid'] for t in T])
        return 100 * ok.mean(), 100 * ok[tid == 0].mean(), 100 * ok[tid > 0].mean()
    x, y = one(a), one(b)
    print(f'  {lab:<10} 一次调用 {x[0]:.2f}(首轮 {x[1]:.2f} 追问 {x[2]:.2f}) | 两次调用 {y[0]:.2f}(首轮 {y[1]:.2f} 追问 {y[2]:.2f})', flush=True)
