#!/usr/bin/env python3
"""e316 P4:各基座不同步池的单链 QM、单链均值、两两执行结果一致率、pass@8、池 QM / IM(复刻栈,无路由,dev 官方 TS)——"基座变强后配置间多样性塌缩"。
用法:p4_diversity.py <标签>=<运行名前缀>[,...](如 q8b=,q4b=q4bf_;前缀空 = 8B 冻结独立运行)"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S = P.S
EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
for spec in sys.argv[1].split(','):
    lab, pre = spec.split('=')
    runs = [pre + c for c in P.runs('dev', False)]
    if not all(os.path.exists(f'src/runs/{r}/traces.jsonl') for r in runs): print(f'{lab}:缺运行,跳过'); continue
    T = S.prepare('dev', EMPTY, runs=runs, tag=f'e316p4_{lab}'); ok = P.okm(T); q = P.pick(T); m = P.metr(T, q)
    A, _ = P.agree(P.sigm(T), ok); off = ~np.eye(8, dtype=bool); acc = 100 * ok.mean(0)
    print(f'{lab:<6} 池 QM {m["QM"]:.2f} IM {m["IM"]:.2f} | 单链 最强 {acc.max():.2f} 均值 {acc.mean():.2f} | 池−均值 {m["QM"] - acc.mean():+.2f} | '
          f'两两一致 {100 * A[off].mean():.1f}% | pass@8 {100 * ok.any(1).mean():.2f} | 逐链 ' + ' '.join(f'{x:.1f}' for x in acc), flush=True)
