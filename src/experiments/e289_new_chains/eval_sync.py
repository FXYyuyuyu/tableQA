#!/usr/bin/env python3
"""e289 部署版(7 链同步共识,去槽 7)train 评估:复刻栈 + 自造测试库口径,对现役 e247t5(8 链同步)。
用法:eval_sync.py <tag>[,<tag>...];e289s = 槽 0 换 e055fp + 执行核对且去槽 7,e289s7 = 只去槽 7(归因对照)。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path.insert(0, os.path.join(REPO, 'src/experiments/e289_new_chains'))
import eval_slot as ES
S = ES.S
SLOT0 = {'e289s': 'e289_e055fp_check', 'e289s7': 'e216_e055fp_firstA', 'e294a': 'e289v_e055fp_check', 'e294b': 'e216_e055fp_firstA'}   # e294:4 票阈值


def main():
    B = ES.label(S.prepare('train')); qb = ES.stats('现役 e247t5(8 链同步)', B)
    Q = {}
    for tag in sys.argv[1].split(','):
        runs = [f'{tag}_{SLOT0[tag]}'] + [f'{tag}_{c}' for c in S.CH['train'][1:7]] + ['e247t5_e147_compedit']   # 槽 7 占位,随后去掉
        T = ES.label(S.prepare('train', runs=runs, tag=f'sync_{tag}'))
        for t in T: t['cands'] = [c for c in t['cands'] if c['slot'] != 7]
        Q[tag] = ES.stats(f'{tag} 7 链同步', T, base=qb, slot=0)
    for x, y in (('e289s7', 'e289s'), ('e294b', 'e294a'), ('e289s', 'e294a'), ('e289s7', 'e294b')):
        if not {x, y} <= set(Q): continue
        a, b = Q[x], Q[y]
        print(f'{y} 对 {x}:赢/输 {sum(q and not p for p, q in zip(a, b))}/{sum(p and not q for p, q in zip(a, b))}')


if __name__ == '__main__':
    main()
