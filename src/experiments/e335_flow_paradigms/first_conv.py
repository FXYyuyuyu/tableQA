#!/usr/bin/env python3
"""e335 首轮(零 GPU,train 设计):首轮错轮的"可学习习惯"自动归类 + 新范式链首轮单链 / 独有正解。
习惯类(胜者 vs gold):取最值写法(ORDER BY LIMIT 1 ↔ = (SELECT MAX/MIN))、模糊匹配(LIKE ↔ =)、差集写法(EXCEPT / NOT IN / LEFT JOIN IS NULL 互换)、
计数口径(COUNT(*) ↔ COUNT(DISTINCT))、多余 LIMIT、投影(* ↔ 列名、id ↔ name);其余 = 非习惯。用法:first_conv.py <sparc|cosql> <train|dev>"""
import os, sys, re, json
from collections import Counter
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], ds, sp]
exec(open('src/experiments/e335_flow_paradigms/first_turn.py').read().split("T = S.set_ctx(A)")[0])   # 复用 first_turn.py 的池载入
T = S.set_ctx(A); W = [S.select(t, prune=False, use_route=False) for t in T]
F = [i for i, t in enumerate(T) if int(t['tid']) == 0]
u = lambda s: ' '.join((s or '').lower().split())
def conv(p, g):
    p, g = u(p), u(g); out = []
    am = lambda s: bool(re.search(r'order by .* limit 1\b', s)); mx = lambda s: bool(re.search(r'=\s*\(\s*select (max|min)', s))
    if (am(p) and mx(g)) or (mx(p) and am(g)): out.append('取最值写法')
    if ('like' in p) != ('like' in g): out.append('LIKE↔=')
    ds_ = lambda s: ('except' in s, 'not in' in s, bool(re.search(r'left join .* is null', s)))
    if any(ds_(p)) and any(ds_(g)) and ds_(p) != ds_(g): out.append('差集写法')
    if ('count ( distinct' in g or 'count(distinct' in g) != ('count ( distinct' in p or 'count(distinct' in p) and 'count' in p and 'count' in g: out.append('COUNT 口径')
    if re.search(r'limit 1\b', p) and not re.search(r'limit', g) and not am(p): out.append('多余 LIMIT')
    sel = lambda s: s.split(' from ')[0]
    if ('*' in sel(g)) != ('*' in sel(p)) and 'count' not in sel(g): out.append('投影 *↔列名')
    elif re.search(r'\bid\b|_id\b', sel(g)) and not re.search(r'\bid\b|_id\b', sel(p)) and 'name' in sel(p): out.append('投影 id↔name')
    return out or ['非习惯']
C = Counter(); Cn = Counter(); Cs = Counter()
for i in F:
    if W[i]['ok']: continue
    k = conv(W[i]['sql'], T[i]['gold']); has = any(c['ok'] for c in T[i]['cands'])
    for x in k: C[x] += 1; (Cs if has else Cn)[x] += 1
err = sum(not W[i]['ok'] for i in F)
print(f'######## {ds} {sp} 首轮错 {err}:' + ', '.join(f'{k} {v}(无正解 {Cn[k]} / 有正解 {Cs[k]})' for k, v in C.most_common()), flush=True)
