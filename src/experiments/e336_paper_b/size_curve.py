#!/usr/bin/env python3
"""e336 图 2:候选数 k 与准确率(选择核心,dev 官方 TS)。7 条候选链的全部 k 子集 vs SC@8 的全部 k 子集,按 k 取平均;另报覆盖率(至少一条正确)。"""
import copy, itertools, sys
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
S = L.S
for ds, (pool, sc) in {'SParC': ('e335ng_s', 'e316sci'), 'CoSQL': ('e335ng_c', 'e316csci')}.items():
    for nm, tag, drop in ((f'{ds} 候选链', pool, {7}), (f'{ds} SC@k', sc, set())):
        T = S.prepare('dev', L.EMPTY, tag=tag)
        for t in T: t['cands'] = [c for c in t['cands'] if c['slot'] not in drop]
        slots = [c['slot'] for c in T[0]['cands']]; ok = np.array([[c['ok'] for c in t['cands']] for t in T])
        line = []
        for k in range(1, len(slots) + 1):
            qm, im, cov = [], [], []
            for keep in itertools.combinations(range(len(slots)), k):
                T2 = [dict(t, cands=[t['cands'][j] for j in keep]) for t in T]
                m = L.metr(T, np.array([bool(L.base_pick(t)['ok']) for t in T2])); qm.append(m['QM']); im.append(m['IM']); cov.append(100 * ok[:, list(keep)].any(1).mean())
            line.append(f'k={k} {np.mean(qm):.2f}/{np.mean(im):.2f}/覆盖 {np.mean(cov):.2f}')
        print(f'{nm}:' + ' | '.join(line), flush=True)
