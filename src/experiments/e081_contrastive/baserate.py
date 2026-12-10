#!/usr/bin/env python3
"""e081 step 16: is the 'wrong over-enumerates the projection' regularity SPECIFIC to failures?

The anatomy measured direction only inside the 137 lost turns - a set conditioned on being wrong.
If the same direction holds on the turns that are currently RIGHT (picked-correct vs the other,
wrong candidates), then it is a property of the candidate population, not a signature of error,
and no rule can exploit it. That is exactly what P1's -1.83 (9 win / 31 loss) suggests.
"""
import json, re, sys, os
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL = list(range(8)); N = len(R)


def proj_of(s):
    m = re.search(r' select (.*?) from ', ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' ')
    return m.group(1) if m else ''


def star(s): return '*' in proj_of(s)
def ncol(s):
    p = proj_of(s); return len(p.split(',')) if p else 0


def naive(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0


def tally(pairs, title):
    gt = lt = eq = 0; sgt = slt = seq = 0
    for a, b in pairs:                       # a = the candidate the rule would keep, b = the other
        na, nb = ncol(a), ncol(b)
        gt += na > nb; lt += na < nb; eq += na == nb
        sa, sb = star(a), star(b)
        sgt += sa and not sb; slt += sb and not sa; seq += sa == sb
    n = len(pairs)
    c1 = (gt-lt)**2/max(gt+lt, 1); c2 = (sgt-slt)**2/max(sgt+slt, 1)
    print(f'\n--- {title} (n={n}) ---')
    print(f'  投影列数  多{gt:4d} / 少{lt:4d} / 同{eq:4d}   净{gt-lt:+5d}  χ²={c1:5.1f}{" SIG" if c1>3.84 else ""}')
    print(f'  SELECT *  有{sgt:4d} / 无{slt:4d} / 同{seq:4d}   净{sgt-slt:+5d}  χ²={c2:5.1f}{" SIG" if c2>3.84 else ""}')


lost, right = [], []
for r in R:
    p = naive(r)
    if not r['oracle_ok']: continue
    if r['cands'][p]['ts']:
        wrong = [i for i in POOL if not r['cands'][i]['ts'] and r['cands'][i]['sql']]
        if wrong: right.append((r['cands'][p]['sql'], r['cands'][wrong[0]]['sql']))
    else:
        ci = next(i for i in POOL if r['cands'][i]['ts'])
        lost.append((r['cands'][p]['sql'], r['cands'][ci]['sql']))

print('=== 同一方向统计,两个互斥子集 ===')
print('  左项 = 朴素规则选中的候选,右项 = 对照候选')
tally(lost, '丢失轮:选中(错) vs 正确候选  —— 这是之前观察到"规律"的地方')
tally(right, '答对轮:选中(对) vs 一个错误候选 —— 若同向,则规律非错误专有')

# base rate of SELECT * among all candidates
tot = sum(1 for r in R for i in POOL if r['cands'][i]['sql'])
st = sum(1 for r in R for i in POOL if r['cands'][i]['sql'] and star(r['cands'][i]['sql']))
stok = sum(1 for r in R for i in POOL if r['cands'][i]['sql'] and star(r['cands'][i]['sql']) and r['cands'][i]['ts'])
nsok = sum(1 for r in R for i in POOL if r['cands'][i]['sql'] and not star(r['cands'][i]['sql']) and r['cands'][i]['ts'])
print(f'\n=== 基础率 ===')
print(f'  全部 {tot} 个候选中用 SELECT * 的 {st} ({100*st/tot:.1f}%)')
print(f'  用 * 的候选 TS 正确率      {100*stok/max(st,1):.1f}%')
print(f'  不用 * 的候选 TS 正确率    {100*nsok/max(tot-st,1):.1f}%')
