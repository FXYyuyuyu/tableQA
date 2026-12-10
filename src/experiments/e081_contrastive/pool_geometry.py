#!/usr/bin/env python3
"""e081 step 26: Q1 + Q4.

Q1 How often is the correct SQL NOT in the largest cluster? That is the exact set the
   largest-cluster rule can never reach, so it bounds every intra-cluster improvement.

Q4 Is the correct/wrong information difference REAL BUT UNCAPTURABLE, or is the difference simply
   TINY? Decisive test: compare the pairwise distance distribution of
     (correct, correct)   vs   (correct, wrong)   vs   (wrong, wrong)
   pairs drawn from the SAME turn. If all three coincide, the pool is ISOTROPIC with respect to
   correctness - the differences are large but carry no directional information. If (correct,wrong)
   is systematically smaller, the candidates are near-misses and the signal is genuinely faint.
"""
import json, re, sys, os, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))


def cl(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def big(r, g): return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else []


# ================= Q1 =================
cat = Counter(); reach = Counter()
for r in R:
    g = cl(r); mem = big(r, g)
    corr = [i for i in POOL if r['cands'][i]['ts']]
    if not corr:
        cat['① 池中无正确答案(能力层)'] += 1; continue
    if not mem:
        cat['④ 全部执行失败/空 → 回退'] += 1; continue
    in_big = [i for i in corr if i in mem]
    if in_big:
        cat['② 正确答案在最大簇内'] += 1
        reach['簇内全对' if len(in_big) == len(mem) else '簇内对错混合'] += 1
    else:
        cat['③ 正确答案不在最大簇(规则必然失效)'] += 1
print('=== Q1:正确答案相对最大簇的位置(全部 1203 轮)===')
for k in sorted(cat): print(f'  {k:34s} {cat[k]:5d}  {100*cat[k]/N:5.2f}%')
print(f'\n  ② 之中: 簇内全对 {reach["簇内全对"]} 轮(代表选谁都对) / '
      f'簇内对错混合 {reach["簇内对错混合"]} 轮(代表选择有意义)')
print(f'\n  ⇒ 最大簇规则的**结构性天花板** = ①+③+④ 全部丢失 = '
      f'{100*(N-cat["② 正确答案在最大簇内"])/N:.2f}% 不可达')
print(f'  ⇒ 其中 ③ **正确答案不在最大簇 = {cat["③ 正确答案不在最大簇(规则必然失效)"]} 轮 '
      f'({100*cat["③ 正确答案不在最大簇(规则必然失效)"]/N:.2f}pp)** —— 任何簇内重排序都够不到')
print(f'  ⇒ 簇内重排序的全部可争夺空间 = 混合簇 {reach["簇内对错混合"]} 轮中当前选错的部分')

# ================= Q4 =================
def toks(s):
    return set(re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|[<>=]+|\*", (s or '').lower()))


def norm_ed(a, b):
    """token-level normalised edit distance (Levenshtein on token sequences)"""
    A = re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|[<>=]+|\*|,|\(|\)", (a or '').lower())
    B = re.findall(r"[a-z_][a-z0-9_]*|'[^']*'|[<>=]+|\*|,|\(|\)", (b or '').lower())
    if not A and not B: return 0.0
    prev = list(range(len(B) + 1))
    for i, x in enumerate(A, 1):
        cur = [i] + [0] * len(B)
        for j, y in enumerate(B, 1):
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (x != y))
        prev = cur
    return prev[-1] / max(len(A), len(B))


def jd(a, b):
    A, B = toks(a), toks(b)
    return 1 - len(A & B) / max(len(A | B), 1)


buckets = {'(对,对)': [[], []], '(对,错)': [[], []], '(错,错)': [[], []]}
for r in R:
    ok = [i for i in POOL if r['cands'][i]['ts'] and r['cands'][i]['sql']]
    bad = [i for i in POOL if not r['cands'][i]['ts'] and r['cands'][i]['sql']]
    for a, b in itertools.combinations(ok, 2):
        buckets['(对,对)'][0].append(jd(r['cands'][a]['sql'], r['cands'][b]['sql']))
        buckets['(对,对)'][1].append(norm_ed(r['cands'][a]['sql'], r['cands'][b]['sql']))
    for a, b in itertools.combinations(bad, 2):
        buckets['(错,错)'][0].append(jd(r['cands'][a]['sql'], r['cands'][b]['sql']))
        buckets['(错,错)'][1].append(norm_ed(r['cands'][a]['sql'], r['cands'][b]['sql']))
    for a in ok:
        for b in bad:
            buckets['(对,错)'][0].append(jd(r['cands'][a]['sql'], r['cands'][b]['sql']))
            buckets['(对,错)'][1].append(norm_ed(r['cands'][a]['sql'], r['cands'][b]['sql']))
print('\n=== Q4:轮内候选两两距离分布(差异是"小"还是"没方向")===')
print(f'  {"配对类型":10s} {"n":>7s} {"token Jaccard距离":>18s} {"归一化编辑距离":>16s}')
for k, (j, e) in buckets.items():
    if not j: continue
    print(f'  {k:10s} {len(j):7d} {np.mean(j):18.3f} {np.mean(e):16.3f}')
jc, ec = np.mean(buckets['(对,对)'][0]), np.mean(buckets['(对,对)'][1])
jx, exx = np.mean(buckets['(对,错)'][0]), np.mean(buckets['(对,错)'][1])
jw, ew = np.mean(buckets['(错,错)'][0]), np.mean(buckets['(错,错)'][1])
print(f'\n  (对,错) / (对,对) 距离比 = {jx/jc:.3f} (Jaccard) , {exx/ec:.3f} (编辑距离)')
print(f'  (错,错) / (对,对) 距离比 = {jw/jc:.3f} (Jaccard) , {ew/ec:.3f} (编辑距离)')
print('  比值≈1 ⇒ 池对"正确性"各向同性:差异真实且不小,但不指向正确性')
print('  比值<<1 ⇒ 错的都是"差一点点"的近似解,信号本身微弱')

# same-cluster only (the intra-cluster reranking surface)
b2 = {'(对,对)': [], '(对,错)': [], '(错,错)': []}
for r in R:
    for s_, mem in cl(r).items():
        ok = [i for i in mem if r['cands'][i]['ts']]; bad = [i for i in mem if not r['cands'][i]['ts']]
        for a, b in itertools.combinations(ok, 2): b2['(对,对)'].append(norm_ed(r['cands'][a]['sql'], r['cands'][b]['sql']))
        for a, b in itertools.combinations(bad, 2): b2['(错,错)'].append(norm_ed(r['cands'][a]['sql'], r['cands'][b]['sql']))
        for a in ok:
            for b in bad: b2['(对,错)'].append(norm_ed(r['cands'][a]['sql'], r['cands'][b]['sql']))
print('\n  --- 仅同簇内(簇内重排序的真实作用面)---')
for k, v in b2.items():
    if v: print(f'  {k:10s} n={len(v):6d}  归一化编辑距离 {np.mean(v):.3f}')
