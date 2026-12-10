#!/usr/bin/env python3
"""e081 step 7: candidate-POOL ablation. Same exec-consensus rule, different pool membership.

Target: drop e054/e056/e057 (the redundant retrieval bloc members), keep e055 + e005 + e007 +
e020 + NL_only. Reports realized QM-TS (consensus) and oracle for each pool, on the shared cache
so every number is directly comparable. Also sweeps all subsets containing e055 as a DIAGNOSTIC
(that sweep is dev-fitted and is NOT a deployable claim - flagged in the output).
"""
import json, itertools
from collections import defaultdict

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
N = len(R)
SHORT = {'e055_retr_k6': 'e055', 'e054_retrieval': 'e054', 'e056_retr_k8': 'e056',
         'e057_retr_embed': 'e057', 'e005_full_qwen': 'e005', 'e007_mult_qwen': 'e007',
         'e020_think_iso_retrieval': 'e020', 'NL_only': 'NL'}
S = [SHORT[n] for n in NAMES]


def run(idx):
    """exec-consensus over the given candidate indices (original priority order preserved)."""
    idx = sorted(idx)
    ok = orc = 0
    picks = {}
    for r in R:
        g = defaultdict(list)
        for i in idx:
            c = r['cands'][i]
            if c['sig'] is not None:
                g[c['sig']].append(i)
        if g:
            bs = max(g, key=lambda s: (len(g[s]), -min(g[s])))
            p = min(g[bs])
        else:
            p = idx[0]
        picks[(r['dialog_id'], r['turn_id'])] = r['cands'][p]['sql']
        ok += r['cands'][p]['ts']
        orc += any(r['cands'][i]['ts'] for i in idx)
    return 100 * ok / N, 100 * orc / N, picks


FULL = list(range(8))
b_ts, b_or, _ = run(FULL)
print(f'=== 基线:8 候选 ===  QM-TS {b_ts:.2f}   oracle {b_or:.2f}\n')

drops = [
    ('去 e054',                    [1]),
    ('去 e056',                    [2]),
    ('去 e057',                    [3]),
    ('去 e054+e056',               [1, 2]),
    ('去 e054+e057',               [1, 3]),
    ('去 e056+e057',               [2, 3]),
    ('★去 e054+e056+e057 (目标)',  [1, 2, 3]),
    ('去 e054+e056+e057+e020',     [1, 2, 3, 6]),
    ('去 e054+e056+e057+NL',       [1, 2, 3, 7]),
    ('只留 e055+e005+e007',        [1, 2, 3, 6, 7]),
]
print(f'{"池子":30s} {"n":>3s} {"QM-TS":>7s} {"Δ":>7s} {"oracle":>8s} {"Δ":>7s}')
for nm, dr in drops:
    keep = [i for i in FULL if i not in dr]
    ts, orc, _ = run(keep)
    print(f'{nm:30s} {len(keep):3d} {ts:7.2f} {ts-b_ts:+7.2f} {orc:8.2f} {orc-b_or:+7.2f}')

print('\n=== 诊断:所有含 e055 的子集(按 QM-TS 排序 top12)===')
print('!!! 这一段是在 dev 上挑池子 = 拟合 dev,不是可部署结论,仅用于看结构 !!!')
rows = []
others = [i for i in FULL if i != 0]
for k in range(0, 8):
    for combo in itertools.combinations(others, k):
        keep = [0] + list(combo)
        ts, orc, _ = run(keep)
        rows.append((ts, orc, keep))
for ts, orc, keep in sorted(rows, reverse=True)[:12]:
    print(f'  {"+".join(S[i] for i in keep):42s} n={len(keep)}  QM-TS {ts:6.2f}  oracle {orc:6.2f}')
print(f'\n  当前 8 候选在全部 {len(rows)} 个子集中的排名: '
      f'{sorted(r[0] for r in rows).index(b_ts) if any(abs(r[0]-b_ts)<1e-9 for r in rows) else -1} / {len(rows)} (从低到高)')
