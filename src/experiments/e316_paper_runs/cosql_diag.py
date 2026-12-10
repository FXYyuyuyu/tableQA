#!/usr/bin/env python3
"""e316 P2d 诊断(零 GPU,复刻栈不剪枝无路由;CoSQL dev 与 SParC dev 同 20 库,判对用 SParC 扩充测试库):SC@8 与程式池(冻结 / 纯范式,不同步)的
单链准确率、两两一致率、pass@8、池 QM / IM,以及 k 条子集曲线 —— 解释 C1 在 CoSQL 上为何不成立。"""
import itertools, os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S = P.S; EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
POOLS = [('SC@8(槽0 采样)', [f'e316csc_s{k}' for k in range(8)], 'e316csci'),
         ('冻结程式池', ['e316c_' + c for c in ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'a7', 'chainrw', 'compedit']], 'e316cns'),
         ('纯范式程式池', ['e316c_' + c for c in ['p0', 'plan2', 'edit', 'p3', 'e005', 'p5', 'chainrw', 'compedit']], 'e316cpn')]
for lab, runs, tag in POOLS:
    T = S.prepare('dev', EMPTY, runs=runs, tag=tag); ok = P.okm(T); q = P.pick(T); m = P.metr(T, q)
    A, _ = P.agree(P.sigm(T), ok); off = ~np.eye(8, dtype=bool); acc = 100 * ok.mean(0)
    print(f'== {lab}:池 QM {m["QM"]:.2f} IM {m["IM"]:.2f} 首轮 {m["T1"]:.2f} 追问 {m["FU"]:.2f} | 单链 均值 {acc.mean():.2f} 最强 {acc.max():.2f} | 两两一致 {100*A[off].mean():.1f}% | pass@8 {100*ok.any(1).mean():.2f}', flush=True)
    print('   逐链 ' + ' '.join(f'{x:.1f}' for x in acc), flush=True)
    cur = []
    for k in (1, 2, 3, 4, 6, 8):
        v = [P.metr(T, P.pick(P.variant(T, drop=tuple(j for j in range(8) if j not in keep))))['QM'] for keep in itertools.combinations(range(8), k)]
        cur.append(f'k={k} {np.mean(v):.2f}')
    print('   子集曲线 ' + '  '.join(cur), flush=True)
