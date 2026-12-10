#!/usr/bin/env python3
"""e336 §5.1:当前 7 链两两同时答错率(两条都错 / 至少一条错),dev 官方 TS(候选 = 修正后 SQL)。按"两条都展开推理 / 有一条不展开"汇总。"""
import itertools, sys
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
THINK = {0: 1, 1: 1, 2: 0, 3: 1, 4: 0, 5: 1, 6: 1}
for ds, tag in (('SParC', 'e335ng_s'), ('CoSQL', 'e335ng_c')):
    T = L.S.prepare('dev', L.EMPTY, tag=tag)
    ok = np.array([[c['ok'] for c in t['cands'] if c['slot'] != 7] for t in T])
    M = np.zeros((7, 7))
    for i, j in itertools.combinations(range(7), 2):
        M[i, j] = M[j, i] = 100 * ((~ok[:, i]) & (~ok[:, j])).sum() / max(((~ok[:, i]) | (~ok[:, j])).sum(), 1)
    both = [M[i, j] for i, j in itertools.combinations(range(7), 2) if THINK[i] and THINK[j]]
    mix = [M[i, j] for i, j in itertools.combinations(range(7), 2) if not (THINK[i] and THINK[j])]
    print(f'== {ds}:两条都展开推理 {min(both):.0f}–{max(both):.0f}%(均值 {np.mean(both):.1f});有一条不展开 {min(mix):.0f}–{max(mix):.0f}%(均值 {np.mean(mix):.1f})')
    print('   ' + '\n   '.join(f'P{i+1} ' + ' '.join('  — ' if i == j else f'{M[i, j]:4.0f}' for j in range(7)) for i in range(7)))
