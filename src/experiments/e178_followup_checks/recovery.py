#!/usr/bin/env python3
"""e178:级联差距来自"上一轮错得多"还是"上一轮错后更难恢复"。各链 P(本轮对 | 本链上一轮错 / 对)。"""
import os, sys
import numpy as np
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
for split in ('train', 'dev'):
    if split == 'train':
        F.VARIANTS = {'A4': ('e177_opfirst_a4', 'e057首轮池', None), 'B': ('e175_opsfirst', 'e057首轮池', None)}
        keys, OK, SIG, FORM = F.load_train()
    else:
        F.VARIANTS = {'A4': ('x', 'e057首轮池', 'e177d_opfirst_a4'), 'B': ('x', 'e057首轮池', 'e175d_opsfirst')}
        keys, OK, SIG, FORM, _ = F.load_dev()
    uk = [k for k in keys if k[1] > 0]
    print(f'\n## {split}')
    for n in ['A4', 'B', 'e055首轮池', '链式改写v2', 'e057首轮池', '两步规划', '编辑式']:
        w = [k for k in uk if not OK[(n, (k[0], k[1] - 1))]]; r = [k for k in uk if OK[(n, (k[0], k[1] - 1))]]
        print(f'  {n:<12} 上一轮错 {len(w):>4} 轮 → 本轮对 {100*np.mean([OK[(n,k)] for k in w]):5.1f}%;上一轮对 {len(r):>4} 轮 → 本轮对 {100*np.mean([OK[(n,k)] for k in r]):5.1f}%')
