#!/usr/bin/env python3
"""e302 train 投票层评估(复刻栈 + 自造测试库口径):现役组成(独立运行版)vs P1(4 程式 × 展开 / 不展开)。另列现役同步池 e247t5 作参照。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path.insert(0, os.path.join(REPO, 'src/experiments/e289_new_chains'))
import eval_slot as ES
S = ES.S
CUR = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
P1 = ['e216_e055fp_firstA', 'e147_plan2', 'e147_chainrw_v2', 'e179_opfirst_a7', 'e147_e005', 'e302t_plan2_nt', 'e302t_chainrw_nt', 'e302t_a7_nt']


def main():
    B = ES.label(S.prepare('train')); ES.stats('参照:现役同步池 e247t5', B)
    C = ES.label(S.prepare('train', runs=CUR, tag='e302_cur')); qc = ES.stats('现役组成(独立运行)', C)
    P = ES.label(S.prepare('train', runs=P1, tag='e302_p1')); ES.stats('P1 程式×推理模式', P, base=qc)
    for i, r in enumerate(P1): ES.stats(f'   P1 槽{i} {r}', P, slot=i)


if __name__ == '__main__':
    main()
