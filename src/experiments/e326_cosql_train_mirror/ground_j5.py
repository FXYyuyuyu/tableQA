#!/usr/bin/env python3
"""e326 步骤 16(J5):投票错轮中"胜者有无依据字面值"的比例，与 gold 无依据字面值对照;以及池内各链无依据率。四缓存。"""
import os, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
import ground_core as GC
from repr_gap import CACHES
if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = S.set_ctx(f()); c = Counter()
        for t in T:
            w = S.select(t, prune=False, use_route=False); wu = GC.UG(w['sql'], t['ctx'])[0] > 0; gu = GC.UG(t['gold'], t['ctx'])[0] > 0
            c['轮'] += 1; c['gold 有无依据'] += gu; c['胜者有无依据'] += wu
            c['胜者有无依据·对'] += wu and w['ok']
            if not w['ok']:
                c['错'] += 1; c['错·胜者有无依据'] += wu; c['错·胜者有·gold无'] += wu and not gu
                c['错·胜者有·gold无·池有对'] += wu and not gu and any(x['ok'] for x in t['cands'])
            c['链候选有无依据'] += sum(GC.UG(x['sql'], t['ctx'])[0] > 0 for x in t['cands'])
        n = c['轮']
        print(f"== {nm}: gold 有无依据 {100*c['gold 有无依据']/n:.1f}% 胜者 {100*c['胜者有无依据']/n:.1f}%(其中对 {c['胜者有无依据·对']})链候选 {100*c['链候选有无依据']/n/8:.1f}% | "
              f"错 {c['错']} 轮:胜者有无依据 {c['错·胜者有无依据']},且 gold 无 {c['错·胜者有·gold无']}(池有对 {c['错·胜者有·gold无·池有对']})", flush=True)
