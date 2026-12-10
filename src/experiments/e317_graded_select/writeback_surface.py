#!/usr/bin/env python3
"""e317-W(零 GPU,J5 先算面):"核验修复写回本链历史"的作用面。现状:R1/R2/R4 只改提交候选,链历史保留原始 SQL。
链-轮 (k, t) 被修复改动(raw ≠ sql)后,看同链 (k, t+1):原始输出是否又要修复(继承原错误、被再次修复)、
修复后仍错(继承且修不回);以及这些下一轮里池提交是否答错(写回可能挽回的上界)。"""
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L

for nm in sys.argv[1:]:
    T = L.load(nm); idx = {(t['did'], t['tid']): i for i, t in enumerate(T)}
    q = np.array([bool(L.base_pick(t)['ok']) for t in T])
    C = Counter(); lost = set(); alive_lost = set()
    for i, t in enumerate(T):
        j = idx.get((t['did'], t['tid'] + 1))
        if j is None: continue
        for k, c in enumerate(t['cands']):
            if not c['raw'] or c['raw'] == c['sql']: continue
            C['修复改动的链-轮(有下一轮)'] += 1
            if not c['ok']: continue
            C['  其中修复后对'] += 1
            n = T[j]['cands'][k]
            if n['raw'] != n['sql']: C['    下一轮同链又被修复(继承、可再修)'] += 1
            if not n['ok']:
                C['    下一轮同链仍错'] += 1
                if not q[j]: lost.add(j)
                if not q[j] and q[i]: alive_lost.add(j)
    print(f'== {nm}:' + ';'.join(f'{k} {v}' for k, v in C.items()))
    print(f'   下一轮池提交错且有"修对后仍错"的链:{len(lost)} 轮;其中本轮提交对(对话仍存活){len(alive_lost)} 轮 = IM 上界约 {100 * len(alive_lost) / len(L.dlgs(T)):.2f}pp(对话数)')
