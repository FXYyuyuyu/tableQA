#!/usr/bin/env python3
"""e081 step 2: audit the three premises behind the contrastive-evidence proposal.
A. Are the 8 candidates really redundant?   B. What does the selection layer actually look like?
C. Is there a contrastive surface a hard check could exploit?
"""
import json, sys, re, itertools
from collections import Counter, defaultdict

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
N = len(R)
print(f'turns={N}  pick={100*sum(r["pick_ok"] for r in R)/N:.2f}  '
      f'oracle={100*sum(r["oracle_ok"] for r in R)/N:.2f}\n')

# ---------- A. redundancy ----------
print('=== A1. 单候选 TS + 独占贡献(只有它对的轮数) ===')
solo = Counter()
for r in R:
    ok = [c['name'] for c in r['cands'] if c['ts']]
    if len(ok) == 1: solo[ok[0]] += 1
for nm in NAMES:
    acc = 100*sum(c['ts'] for r in R for c in r['cands'] if c['name'] == nm)/N
    print(f'  {nm:26s} TS {acc:5.2f}   独占正确 {solo[nm]:3d} 轮 ({100*solo[nm]/N:.2f}pp)')

print('\n=== A2. 两两一致率(正确性一致 / 执行签名相同 / SQL 字面相同) ===')
print(f'  {"pair":40s} {"corr一致":>8s} {"同签名":>7s} {"同SQL":>7s}')
pairs = []
for a, b in itertools.combinations(range(len(NAMES)), 2):
    agr = sum(r['cands'][a]['ts'] == r['cands'][b]['ts'] for r in R)/N
    sg = sum(r['cands'][a]['sig'] is not None and r['cands'][a]['sig'] == r['cands'][b]['sig']
             for r in R)/N
    sq = sum(r['cands'][a]['sql'].strip().lower() == r['cands'][b]['sql'].strip().lower() for r in R)/N
    pairs.append((sg, NAMES[a], NAMES[b], agr, sq))
for sg, a, b, agr, sq in sorted(pairs, reverse=True):
    print(f'  {a[:18]+" x "+b[:18]:40s} {100*agr:7.1f}% {100*sg:6.1f}% {100*sq:6.1f}%')

print('\n=== A3. 逐个移除候选后的 oracle(测冗余) ===')
base = sum(r['oracle_ok'] for r in R)/N
for i, nm in enumerate(NAMES):
    o = sum(any(c['ts'] for j, c in enumerate(r['cands']) if j != i) for r in R)/N
    print(f'  去掉 {nm:26s} oracle {100*o:5.2f}  (Δ {100*(o-base):+.2f})')
grp = {'检索簇(e055/054/056/057)': [0,1,2,3], 'no-think(e005/e007)': [4,5],
       'e020': [6], 'NL_only': [7]}
print('  --- 成组移除 ---')
for g, idx in grp.items():
    o = sum(any(c['ts'] for j, c in enumerate(r['cands']) if j not in idx) for r in R)/N
    print(f'  去掉 {g:26s} oracle {100*o:5.2f}  (Δ {100*(o-base):+.2f})')
print('  --- 只保留一个检索变体(e055)+其余 ---')
keep = [0,4,5,6,7]
o = sum(any(c['ts'] for j, c in enumerate(r['cands']) if j in keep) for r in R)/N
print(f'  5 候选 oracle {100*o:5.2f} (Δ {100*(o-base):+.2f}) —— 检索簇 4->1 只损失这么多')

# ---------- B. selection layer ----------
SEL = [r for r in R if r['oracle_ok'] and not r['pick_ok']]
print(f'\n=== B. 选择层 {len(SEL)} 轮 ({100*len(SEL)/N:.2f}pp):正确答案在池中却没选中 ===')
gs, single, tie, picked_bigger = Counter(), 0, 0, 0
for r in SEL:
    sizes = r['group_sizes']
    corr_sigs = {r['cands'][i]['sig'] for i in range(8) if r['cands'][i]['ts']
                 and r['cands'][i]['sig'] is not None}
    psig = r['cands'][r['pick']]['sig']
    csz = max([sizes.get(str(s), 0) for s in corr_sigs], default=0)
    psz = sizes.get(str(psig), 0)
    gs[(psz, csz)] += 1
    single += (csz == 1)
    tie += (csz == psz)
    picked_bigger += (psz > csz)
print(f'  正确簇规模=1(孤例)          : {single:3d} ({100*single/max(len(SEL),1):.1f}%)')
print(f'  正确簇与被选簇同规模(平局)  : {tie:3d} ({100*tie/max(len(SEL),1):.1f}%)')
print(f'  被选簇严格更大(多数派错了)  : {picked_bigger:3d} ({100*picked_bigger/max(len(SEL),1):.1f}%)')
print('  (被选簇规模, 正确簇规模) 分布 top10:')
for (p, c), n in gs.most_common(10):
    print(f'    picked={p} correct={c} : {n}')

print('\n  正确候选的身份分布(谁在这些轮上是对的):')
who = Counter()
for r in SEL:
    for c in r['cands']:
        if c['ts']: who[c['name']] += 1
for nm, n in who.most_common():
    print(f'    {nm:26s} {n:3d}')

# ---------- C. contrastive surface ----------
def clauses(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    d = {}
    d['distinct'] = 'distinct' in s
    d['agg'] = tuple(sorted(set(re.findall(r'\b(count|sum|avg|min|max)\s*\(', s))))
    d['tables'] = tuple(sorted(set(re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', s))))
    m = re.search(r' select (.*?) from ', s)
    d['proj'] = re.sub(r'\s+', '', m.group(1)) if m else ''
    d['n_join'] = s.count(' join ')
    d['where'] = bool(re.search(r'\bwhere\b', s))
    d['group'] = bool(re.search(r'\bgroup by\b', s))
    d['order'] = bool(re.search(r'\border by\b', s))
    d['limit'] = bool(re.search(r'\blimit\b', s))
    d['nested'] = s.count('select') > 1
    return d

print(f'\n=== C. 被选(错) vs 正确候选,差在哪个成分 ({len(SEL)} 轮) ===')
diff = Counter(); only = Counter()
for r in SEL:
    p = clauses(r['cands'][r['pick']]['sql'])
    ci = next(i for i in range(8) if r['cands'][i]['ts'])
    g = clauses(r['cands'][ci]['sql'])
    ds = [k for k in p if p[k] != g[k]]
    for k in ds: diff[k] += 1
    only[tuple(sorted(ds)) if ds else ('<无结构差异>',)] += 1
for k, n in diff.most_common():
    print(f'  {k:10s} 不同: {n:3d} ({100*n/len(SEL):.1f}%)')
print('\n  差异组合 top8:')
for k, n in only.most_common(8):
    print(f'    {"+".join(k):45s} {n:3d}')
