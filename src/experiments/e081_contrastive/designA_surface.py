#!/usr/bin/env python3
"""e081 step 9: the SURFACE and CEILING of design A (intra-cluster representative choice), on the
7-candidate pool (e054 dropped). All members of one cluster return IDENTICAL rows+ncols on the dev
DB, so only SQL-level properties can separate them - and TS (multi-DB) can still tell them apart.
Mines which SQL properties actually do."""
import json, re, sys, os
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
POOL = [0, 2, 3, 4, 5, 6, 7]                       # drop e054 (index 1)
N = len(R)


def clusters(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def picked_cluster(r, pool):
    g = clusters(r, pool)
    if not g: return None, None
    bs = max(g, key=lambda s: (len(g[s]), -min(g[s])))
    return bs, g[bs]


base = ceil = nomix = mixed = 0
mix_turns = []
for r in R:
    bs, mem = picked_cluster(r, POOL)
    if mem is None:
        base += r['cands'][POOL[0]]['ts']; continue
    rep = min(mem)
    base += r['cands'][rep]['ts']
    anyok = any(r['cands'][i]['ts'] for i in mem)
    ceil += anyok
    if anyok and not all(r['cands'][i]['ts'] for i in mem):
        mixed += 1; mix_turns.append((r, mem))
    else:
        nomix += 1
print(f'=== 设计 A 的面(7 候选池, e054 已去)===')
print(f'  当前(按优先序取代表)    QM-TS {100*base/N:.2f}')
print(f'  完美簇内代表选择(上界)  QM-TS {100*ceil/N:.2f}   ← 设计 A 的天花板')
print(f'  可争夺空间              {100*(ceil-base)/N:.2f}pp')
print(f'  被选簇内"对错混合"的轮数 {mixed}  (其余 {nomix} 轮簇内全对或全错,代表选谁都一样)')

# how often does the current priority-order representative already get it right, among mixed turns?
win = sum(1 for r, mem in mix_turns if r['cands'][min(mem)]['ts'])
print(f'  混合轮中现规则已选对    {win}/{mixed} ({100*win/max(mixed,1):.1f}%)')
print(f'  => 最多还能赢 {mixed-win} 轮 = {100*(mixed-win)/N:.2f}pp')

# ---- which SQL properties separate correct from incorrect INSIDE a cluster ----
def feats(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    m = re.search(r' select (.*?) from ', s)
    proj = m.group(1) if m else ''
    tabs = re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', s)
    body = re.sub(r' select .*? from ', ' ', s)
    unused = sum(1 for t in set(tabs) if t not in proj and body.count(t) <= 1)
    return {
        'SELECT *': '*' in proj,
        'DISTINCT': 'distinct' in s,
        '子查询': s.count('select') > 1,
        'LIMIT无ORDER': bool(re.search(r'\blimit\b', s)) and not re.search(r'\border by\b', s),
        '有别名T1': bool(re.search(r'\bas t\d\b', s)),
        f'join数>=2': s.count(' join ') >= 2,
        '有冗余表': unused > 0,
        '投影带表前缀': '.' in proj,
        '投影多列': len(proj.split(',')) > 1,
        'GROUP BY': bool(re.search(r'\bgroup by\b', s)),
        '聚合函数': bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
    }

agg = defaultdict(lambda: [0, 0, 0, 0])   # feat -> [ok_with, n_with, ok_without, n_without]
for r, mem in mix_turns:
    for i in mem:
        f = feats(r['cands'][i]['sql']); ok = r['cands'][i]['ts']
        for k, v in f.items():
            if v: agg[k][0] += ok; agg[k][1] += 1
            else: agg[k][2] += ok; agg[k][3] += 1
print(f'\n=== 混合簇内 {sum(len(m) for _, m in mix_turns)} 个候选:各属性下的 TS 正确率 ===')
print(f'  {"属性":16s} {"具备时":>16s} {"不具备时":>16s} {"差":>8s}')
rows = []
for k, (a, na, b, nb) in agg.items():
    if na < 15 or nb < 15: continue
    pa, pb = a/na, b/nb
    rows.append((abs(pa-pb), k, pa, na, pb, nb))
for _, k, pa, na, pb, nb in sorted(rows, reverse=True):
    print(f'  {k:16s} {100*pa:8.1f}% (n={na:4d}) {100*pb:8.1f}% (n={nb:4d}) {100*(pa-pb):+7.1f}')
