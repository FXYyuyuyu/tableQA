#!/usr/bin/env python3
"""e326 步骤 6:每条链的 原库口径 / TS 口径 准确率与差(脆弱度),CoSQL train(e326)与 SParC train(e278)。"""
import json, os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import load_sparc_train_ts
if __name__ == '__main__':
    for nm, ex, ts in (('CoSQL train', S.prepare('train', tag='e326ts'), json.load(open('src/experiments/e273_select_train/cache_train_e326ts_TS.json'))),
                       ('SParC train', S.prepare('train'), load_sparc_train_ts())):
        n = len(ex); line = nm
        for k in range(8):
            a = sum(t['cands'][k]['ok'] for t in ex) / n * 100; b = sum(t['cands'][k]['ok'] for t in ts) / n * 100
            line += f' | 槽{k} {a:.1f}/{b:.1f} 差 {a-b:.1f}'
        w = [S.select(t, prune=False, use_route=False) for t in ts]; we = [S.select(t, prune=False, use_route=False) for t in ex]
        line += f' | 胜者 {100*sum(c["ok"] for c in we)/n:.1f}/{100*sum(c["ok"] for c in w)/n:.1f}'
        print(line, flush=True)
