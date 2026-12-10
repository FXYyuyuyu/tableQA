#!/usr/bin/env python3
"""e319 单链(复刻栈判对,R1/R2/R4 修复后,CoSQL dev,TS 用 SParC 扩充库):各槽换成 CoSQL train 建的资源前后 —— 首轮 / 追问 / 全量。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S = P.S; EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
def one(r):
    T = S.prepare('dev', EMPTY, runs=[r] * 8, tag=f'e319one_{r}'); ok = P.okm(T)[:, 0]; tid = np.array([t['tid'] for t in T])
    return 100 * ok.mean(), 100 * ok[tid == 0].mean(), 100 * ok[tid > 0].mean()
for lab, a, b in (('槽 0 首轮经验', 'e319c_e055fp_lesson', 'e316c_e055fp_lesson'), ('槽 6 改写示例库', 'e319c_chainrw', 'e316c_chainrw'),
                  ('槽 5 A7 目录(带门控)', 'e319c_a7', 'e316c_a7'), ('槽 5 A7 目录(去门控)', 'e319c_a7ng', 'e318c_a7ng'),
                  ('参照:无经验六行', 'e316c_p0', 'e316c_p0')):
    if not all(os.path.exists(f'src/runs/{r}/traces.jsonl') for r in (a, b)): print(f'{lab}:缺运行'); continue
    x, y = one(a), one(b)
    print(f'{lab:<16} CoSQL 资源 {x[0]:.2f}(首轮 {x[1]:.2f} 追问 {x[2]:.2f}) | SParC 资源 {y[0]:.2f}(首轮 {y[1]:.2f} 追问 {y[2]:.2f})', flush=True)
