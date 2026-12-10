#!/usr/bin/env python3
"""e333 步骤 1b:同簇代表错(胜簇里有 TS 对成员、现代表 TS 错)的 IM 上限，与胜簇内 TS 对 / 错成员的写法差异。"""
import sys
from collections import Counter
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e331_divergence_repair')
from diag import S, load, metr

if __name__ == '__main__':
    for nm in sys.argv[1:] or ['CoSQL train', 'CoSQL dev', 'SParC train', 'SParC dev']:
        T = load(nm); B = [S.select(t, prune=False, use_route=False) for t in T]; ok = [b['ok'] for b in B]
        q, im, D = metr(T, ok)
        single = {d for d, v in D.items() if sum(not o for _, o in v) == 1}
        n = h = 0; ok2 = list(ok); sz = Counter()
        for i, (t, b, o) in enumerate(zip(T, B, ok)):
            if o: continue
            e = S.exq(b['sql'], t['db'])
            if not e: continue
            mem = [c for c in t['cands'] if (S.exq(c['sql'], t['db']) or {}).get('sig') == e['sig']]
            if any(c['ok'] for c in mem):
                n += 1; h += t['did'] in single; ok2[i] = True; sz[(sum(c['ok'] for c in mem), len(mem))] += 1
        q2, im2, _ = metr(T, ok2)
        print(f'{nm}:同簇代表错 {n} 轮(只错一轮段首错 {h});完美簇内代表 {q:.2f}/{im:.2f} → {q2:.2f}/{im2:.2f};(TS 对成员数, 簇大小) 前 8:{sz.most_common(8)}', flush=True)
