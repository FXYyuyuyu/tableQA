#!/usr/bin/env python3
"""e326 步骤 14:U 用于簇间平票破平(票数相同才看:簇内最少无依据字面值数少者优先，再按槽号)。在 U+NOJ2+IXPREF 之上，四缓存。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
assert os.environ.get('UGROUND') == '1'
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
import ground_core as GC
from repr_gap import CACHES
from repr_rule import metr


def key(t, g, cands, s):
    return (len(g[s]), -min(GC.UG(cands[j]['sql'], t['ctx'])[0] for j in g[s]), -min(cands[j]['slot'] for j in g[s]))


if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = S.set_ctx(f()); b = [S.select(t, prune=False, use_route=False) for t in T]; bq, bi, BD = metr(T, [c['ok'] for c in b])
        v = [S.select(t, prune=False, use_route=False, cluster_key=key) for t in T]; q, i, VD = metr(T, [c['ok'] for c in v])
        fire = sum(x['sql'] != y['sql'] for x, y in zip(b, v)); w = sum(y['ok'] and not x['ok'] for x, y in zip(b, v)); l = sum(x['ok'] and not y['ok'] for x, y in zip(b, v))
        dw = sum(all(VD[d]) and not all(BD[d]) for d in BD); dl = sum(all(BD[d]) and not all(VD[d]) for d in BD)
        print(f'{nm:12s} {bq:.2f}/{bi:.2f} 平票破平: 开火 {fire} 轮 {w}/{l} 段 {dw}/{dl} Δ {q-bq:+.2f}/{i-bi:+.2f}', flush=True)
