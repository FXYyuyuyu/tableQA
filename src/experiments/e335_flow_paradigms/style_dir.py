#!/usr/bin/env python3
"""e335 首轮习惯方向(零 GPU,train):gold 与部署池胜者在几类写法上的分布(全部轮 / 首轮)。用法:style_dir.py <sparc|cosql>"""
import os, sys, re
from collections import Counter
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
from slot_swap import S, labeled
ds = sys.argv[1]
BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
      'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
T = S.set_ctx([dict(t, cands=t['cands'][:7]) for t in labeled(ds, BR[0].split(','), BR[1])])
W = [S.select(t, prune=False, use_route=False) for t in T]
u = lambda s: ' '.join((s or '').lower().split())
def style(s):
    s = u(s); o = []
    if re.search(r'\bexcept\b', s): o.append('差集:EXCEPT')
    if re.search(r'not in \(', s): o.append('差集:NOT IN')
    if re.search(r'left join .* is null', s): o.append('差集:LEFT JOIN IS NULL')
    if re.search(r'order by [^()]*limit 1\b', s) and re.search(r'\b(max|min)\b|desc|asc|order by', s): o.append('最值:ORDER BY LIMIT 1')
    if re.search(r'=\s*\(\s*select (max|min)', s): o.append('最值:= (SELECT MAX/MIN)')
    if ' like ' in s: o.append('匹配:LIKE')
    if re.search(r'count\s*\(\s*distinct', s): o.append('计数:COUNT(DISTINCT)')
    elif re.search(r'count\s*\(', s): o.append('计数:COUNT(*)/列')
    return o
for name, idx in (('全部轮', range(len(T))), ('首轮', [i for i, t in enumerate(T) if int(t['tid']) == 0])):
    G = Counter(x for i in idx for x in style(T[i]['gold'])); P = Counter(x for i in idx for x in style(W[i]['sql']))
    print(f'{ds} train {name}(n={len(idx)}):' + '; '.join(f'{k} gold {G[k]} / 池 {P[k]}' for k in sorted(set(G) | set(P))), flush=True)
