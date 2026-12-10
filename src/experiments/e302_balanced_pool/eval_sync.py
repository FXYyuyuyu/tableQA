#!/usr/bin/env python3
"""e302 P1 同步版 train 评估(复刻栈 + 自造测试库口径),对现役同步池 e247t5。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [os.path.join(REPO, 'src/experiments/e289_new_chains'), os.path.join(REPO, 'src/experiments/e302_balanced_pool')]
import eval_slot as ES
import evaluate as EV
S = ES.S


def main():
    B = ES.label(S.prepare('train')); qb = ES.stats('现役同步池 e247t5', B)
    P = ES.label(S.prepare('train', runs=['e302s_' + r for r in EV.P1], tag='e302s'))
    ES.stats('P1 同步版', P, base=qb)
    for i, r in enumerate(EV.P1): ES.stats(f'   槽{i} {r}', P, slot=i)


if __name__ == '__main__':
    main()
