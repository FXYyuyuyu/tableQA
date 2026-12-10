#!/usr/bin/env python3
"""e316 P1 前置:SC@8 的基座链按 train 镜像集定(J8)—— 不同步运行中单链 QM 最高者;排除 A7(槽 5,其门控读其余链答案,不是独立单链)。
写 sc_base.txt = 对应的 dev 运行名。缓存与 p0_core 共用(tag e316n)。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e289_new_chains')]
import sel as S
import eval_slot as ES
T = ES.label(S.prepare('train', runs=list(S.CH['train']), tag='e316n'))
acc = 100 * np.array([[bool(c['ok']) for c in t['cands']] for t in T]).mean(0)
DEV = list(S.CH['dev']); DEV[7] = 'e312d_p7'
for k in range(8): print(f'槽{k} train {S.CH["train"][k]:<28} 单链 QM {acc[k]:.2f}  dev 运行 {DEV[k]}')
k = max((k for k in range(8) if k != 5), key=lambda k: acc[k])
print(f'SC@8 基座 = 槽{k} {DEV[k]}(train 单链 {acc[k]:.2f})')
open(os.path.join(REPO, 'src/experiments/e316_paper_runs/sc_base.txt'), 'w').write(DEV[k])
