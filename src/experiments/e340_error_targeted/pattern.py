#!/usr/bin/env python3
"""e340(零 GPU):用 AST 成分把错 SQL 对 gold 的差异分成"多写 / 少写 / 改写",按链与按错误区统计。用法:pattern.py <sparc|cosql> <train|dev>
多写 = 候选比 gold 多出成分(多表 / 多输出 / 多条件 / 多分组 / 多排序)且没有少;少写 = 反之;改写 = 有多有少;同成分 = 五成分相同。"""
import sys, pickle, json
from collections import Counter
sys.path[:0] = ['src', 'src/experiments/e335_flow_paradigms']
from delta_parts import parts
ds, sp = sys.argv[1], sys.argv[2]
A = pickle.load(open(f'src/experiments/e340_error_targeted/anat_{ds}_{sp}.pkl', 'rb')); T = A['turns']; OK = A['OK']; n = A['n']; FT = A['FT']; K = 7
def rel(a, b):
    p, q = parts(a), parts(b)
    if not p or not q: return ('解析失败', ())
    more, less = set(), set()
    for k in ('FROM', 'OUTPUT', 'WHERE'):
        if p[k] - q[k]: more.add(k)
        if q[k] - p[k]: less.add(k)
    for k in ('GROUP', 'ORDER'):
        if p[k] != q[k]:
            if p[k] == '|': less.add(k)
            elif q[k] == '|': more.add(k)
            else: more.add(k); less.add(k)
    if not more and not less: return ('同成分', ())
    if more and not less: return ('多写', tuple(sorted(more)))
    if less and not more: return ('少写', tuple(sorted(less)))
    return ('改写', tuple(sorted(more | less)))
def line(lab, I, f):
    c = Counter(); d = Counter()
    for i in I:
        r, ps = rel(f(i), T[i]['gold']); c[r] += 1
        if r in ('多写', '少写'):
            for p in ps: d[(r, p)] += 1
    N = max(1, len(I))
    print(f'  {lab}({len(I)}):' + ' '.join(f'{k} {100 * c[k] / N:.0f}%' for k in ('多写', '少写', '改写', '同成分', '解析失败')) + ' | ' + ' '.join(f'{k[0]}{k[1]} {100 * v / N:.0f}' for k, v in d.most_common(7)))
W = [i for i in range(n) if not A['WOK'][i]]
H = [i for i in W if sum(OK[i]) > 0]; Z = [i for i in W if sum(OK[i]) == 0]
print(f'#### {ds} {sp}')
line('胜者错·池有正解', H, lambda i: T[i]['win']); line('胜者错·池无正解', Z, lambda i: T[i]['win'])
for k in range(K):
    line(f'P{k} 所有错轮', [i for i in range(n) if not OK[i][k] and T[i]['sqls'][k]], lambda i, k=k: T[i]['sqls'][k])
# 救场:胜者错而 Pk 对时,Pk 相对胜者是更简单吗(AST 节点数)
import sqlglot
def size(s):
    try: return sum(1 for _ in sqlglot.parse_one((s or '').replace('"', "'"), read='sqlite').walk())
    except Exception: return None
for k in range(K):
    I = [i for i in H if OK[i][k]]; a = b = e = 0
    for i in I:
        x, y = size(T[i]['sqls'][k]), size(T[i]['win'])
        if x is None or y is None: continue
        a += x < y; b += x > y; e += x == y
    print(f'  P{k} 救场 {len(I)} 轮:比胜者简单 {a} 复杂 {b} 相同 {e}')
sz = lambda k: sum(s for s in (size(T[i]['sqls'][k]) for i in range(n)) if s) / n
print('  平均 AST 节点:' + ' '.join(f'P{k} {sz(k):.1f}' for k in range(K)) + f' gold {sum(s for s in (size(T[i]["gold"]) for i in range(n)) if s) / n:.1f}')
