#!/usr/bin/env python3
"""e326 步骤 12:获胜簇内成员在"是否有 ORDER BY"上分歧的轮:代表有/无、哪边 TS 对;线索 = 问句排序词 / 上一轮提交有 ORDER BY。"""
import os, re, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES, winners
OB = lambda s: bool(re.search(r'\border\s+by\b', s or '', re.I))
CUE = re.compile(r'\b(sort|sorted|order|ordered|ascending|descending|alphabetical|alphabetically|rank|ranked|arrange)\b', re.I)
if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); prev = {}; c = Counter()
        R = [(t,) + winners(t) for t in T]
        for t, ch, mem in R: prev[(t['did'], t['tid'])] = ch['sql']
        for t, ch, mem in R:
            has = [OB(m['sql']) for m in mem]
            if all(has) or not any(has): continue
            if not any(m['ok'] for m in mem): c['分歧·全错'] += 1; continue
            okh = {OB(m['sql']) for m in mem if m['ok']}
            cue = bool(CUE.search(t['q'])); pv = OB(prev.get((t['did'], t['tid'] - 1), ''))
            key = f"分歧·代表{'有' if OB(ch['sql']) else '无'}·对{'有' if okh == {True} else '无' if okh == {False} else '都'}·线索{'问' if cue else ''}{'前' if pv else ''}"
            c[key] += 1
        print(f'== {nm}: ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items())), flush=True)
