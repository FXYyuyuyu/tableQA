#!/usr/bin/env python3
"""e326 步骤 9:只错一轮段的错轮 × 最小差异类型(e325 mindiff.kind),四缓存对照;按 首轮/追问、池有无 TS 对 分。"""
import os, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e324_result_ref', 'src/experiments/e325_cosql_errors']
import sel as S
from repr_gap import CACHES
from mindiff import kind
from clause_diag import parts
if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); W = [S.select(t, prune=False, use_route=False) for t in T]; D = defaultdict(list)
        for t, w in zip(T, W): D[t['did']].append(w['ok'])
        c = Counter(); n = 0
        for t, w in zip(T, W):
            if w['ok'] or sum(not x for x in D[t['did']]) != 1: continue
            k = kind(parts(w['sql']), parts(t['gold']), w['sql'], t['gold']); k = '多处不同' if k.startswith('多处') else k
            c[k] += 1; n += 1
        print(f'== {nm} 只错一轮段的错轮 {n}(每段 {100/len(D):.2f}pp): ' + ', '.join(f'{k} {v}({100*v/n:.0f}%)' for k, v in c.most_common()), flush=True)
