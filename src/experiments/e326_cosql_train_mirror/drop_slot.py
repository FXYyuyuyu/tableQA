#!/usr/bin/env python3
"""e326 步骤 8:投票时去掉某一槽(7 票，事后留一;同步历史不变 ⇒ 低估经历史的作用),四缓存 ΔQM/ΔIM 与轮/段赢输。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
from repr_rule import metr
if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); b = [S.select(t, prune=False, use_route=False) for t in T]; bq, bi, BD = metr(T, [c['ok'] for c in b]); line = f'{nm:12s} {bq:.2f}/{bi:.2f}'
        for k in range(8):
            T2 = [dict(t, cands=[c for c in t['cands'] if c['slot'] != k]) for t in T]
            v = [S.select(t, prune=False, use_route=False) for t in T2]; q, i, VD = metr(T2, [c['ok'] for c in v])
            dw = sum(all(VD[d]) and not all(BD[d]) for d in BD); dl = sum(all(BD[d]) and not all(VD[d]) for d in BD)
            line += f' | -{k} {q-bq:+.2f}/{i-bi:+.2f} ({dw}/{dl})'
        print(line, flush=True)
