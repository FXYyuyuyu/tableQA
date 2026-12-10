#!/usr/bin/env python3
"""e081 step 14: anatomy of the 70.16 -> oracle gap.

Pairs each lost turn's (picked-WRONG sql, in-pool CORRECT sql) and asks: are the differences
DIRECTIONAL? A direction is what a deterministic harvesting rule needs - "wrong is systematically
broader/narrower" is actionable; "wrong differs" is not. Also compares both against GOLD to see
which side of gold the error falls on.
"""
import json, re, sys, os
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
POOL = list(range(8)); N = len(R)


def cl(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def f(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    m = re.search(r' select (.*?) from ', s)
    proj = m.group(1) if m else ''
    return dict(ncol=len(proj.split(',')) if proj else 0,
                star=int('*' in proj),
                ntab=len(set(re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', s))),
                njoin=s.count(' join '),
                nest=int(s.count('select') > 1),
                agg=int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                grp=int(bool(re.search(r'\bgroup by\b', s))),
                whr=int(bool(re.search(r'\bwhere\b', s))),
                ncond=len(re.findall(r'\b(and|or)\b', s)),
                dist=int('distinct' in s),
                lim=int(bool(re.search(r'\blimit\b', s))),
                ordb=int(bool(re.search(r'\border by\b', s))),
                L=len(s))


SEL = []
for r in R:
    g = cl(r)
    p = min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0
    if r['cands'][p]['ts'] or not r['oracle_ok']: continue
    ci = next(i for i in POOL if r['cands'][i]['ts'])
    psig = r['cands'][p]['sig']
    kind = ('A同簇' if r['cands'][ci]['sig'] == psig
            else 'C正确空/败' if r['cands'][ci]['sig'] is None
            else 'D全崩' if psig is None else 'B选错簇')
    SEL.append((r, p, ci, kind))
print(f'=== 丢失的 {len(SEL)} 轮 ===')
KEYS = ['ncol', 'star', 'ntab', 'njoin', 'nest', 'agg', 'grp', 'whr', 'ncond', 'dist', 'lim', 'ordb', 'L']
LAB = {'ncol': '投影列数', 'star': 'SELECT *', 'ntab': '表数', 'njoin': 'join数', 'nest': '子查询',
       'agg': '聚合', 'grp': 'GROUP BY', 'whr': 'WHERE', 'ncond': '条件数', 'dist': 'DISTINCT',
       'lim': 'LIMIT', 'ordb': 'ORDER BY', 'L': 'SQL长度'}


def direction(subset, title):
    if not subset: return
    print(f'\n--- {title} (n={len(subset)}) ---')
    print(f'  {"维度":10s} {"错>对":>7s} {"错<对":>7s} {"相同":>7s} {"净方向":>9s}')
    for k in KEYS:
        gt = lt = eq = 0
        for r, p, ci, _ in subset:
            a = f(r['cands'][p]['sql'])[k]; b = f(r['cands'][ci]['sql'])[k]
            gt += a > b; lt += a < b; eq += a == b
        net = gt - lt
        flag = ''
        if gt + lt >= 12:
            chi = (gt - lt) ** 2 / (gt + lt)
            flag = f'  χ²={chi:.1f}{" SIG" if chi > 3.84 else ""}'
        print(f'  {LAB[k]:10s} {gt:7d} {lt:7d} {eq:7d} {net:+9d}{flag}')


direction(SEL, '全部丢失轮:被选(错) vs 正确候选')
for kd in ['B选错簇', 'A同簇']:
    direction([x for x in SEL if x[3] == kd], kd)

# ---- vs GOLD: which side does the error fall on ----
print('\n=== 与 gold 比:错误落在 gold 的哪一侧 ===')
print(f'  {"维度":10s} {"错>gold":>8s} {"错<gold":>8s} {"对>gold":>8s} {"对<gold":>8s}')
for k in KEYS:
    a1 = a2 = b1 = b2 = 0
    for r, p, ci, _ in SEL:
        gv = f(r['gold'])[k]
        pv = f(r['cands'][p]['sql'])[k]; cv = f(r['cands'][ci]['sql'])[k]
        a1 += pv > gv; a2 += pv < gv; b1 += cv > gv; b2 += cv < gv
    print(f'  {LAB[k]:10s} {a1:8d} {a2:8d} {b1:8d} {b2:8d}')

# ---- who is right, conditioned on op / depth ----
print('\n=== 正确候选身份 × 操作类型(丢失轮)===')
tab = defaultdict(Counter); tot = Counter()
for r, p, ci, _ in SEL:
    op = classify_op(r['question'])
    tot[op] += 1
    for i in POOL:
        if r['cands'][i]['ts']: tab[op][NAMES[i]] += 1
print(f'  {"op":12s} {"n":>4s}  ' + ' '.join(f'{n.split("_")[0][:5]:>6s}' for n in NAMES))
for op in sorted(tot, key=lambda o: -tot[o]):
    print(f'  {op:12s} {tot[op]:4d}  ' + ' '.join(f'{tab[op][n]:6d}' for n in NAMES))

print('\n=== 丢失轮 × 轮深 ===')
d = Counter(r['turn_id'] for r, _, _, _ in SEL)
alld = Counter(r['turn_id'] for r in R)
for t in sorted(alld):
    if alld[t] < 20: continue
    print(f'  turn {t}: 丢失 {d[t]:3d} / 总 {alld[t]:4d} = {100*d[t]/alld[t]:.1f}%')
