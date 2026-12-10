#!/usr/bin/env python3
"""e249 J5(train,零 GPU):e055fp 链(e216A)追问轮投影错误的结构。
继承维度:gold 本轮投影是否沿用 gold 上一轮投影;预测本轮投影是否沿用本链上一轮投影 ⇒ 该换没换 / 该留没留 / 都换但换错 / 都留(上一轮已错的级联)。
形态维度:预测 ⊃ gold(多列)/ ⊂(少列)/ * 对列名 / 列名对 * / 聚合不同 / 同列数不同列。另报每类的问句样例。用法:proj_err.py"""
import json, os, sys, random
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e249_how_oracle', 'src/experiments/e248_ops_check']
sys.argv = sys.argv[:1] + ['train']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import proj_j5 as PJ

A = {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))}
fo = sorted((k for k in A if k[1] > 0), key=lambda k: (int(k[0]), k[1]))
C = Counter(); EX = defaultdict(list)


def shape(p, g):
    if p is None or g is None: return '解析失败'
    if p == g: return '对'
    if '*' in g and '*' not in p: return '列名(gold 是 *)'
    if '*' in p and '*' not in g: return '*(gold 是列名)'
    agg = lambda s: {x for x in s if '(' in x}
    if agg(p) != agg(g) and (p - agg(p)) == (g - agg(g)): return '聚合不同'
    if p > g: return '多列'
    if p < g: return '少列'
    return '列不同'


for k in fo:
    pk = (k[0], k[1] - 1)
    g, gp = PJ.proj(A[k]['gold']), PJ.proj(A[pk]['gold'])
    p, pp = PJ.proj(A[k]['pred_sql']), PJ.proj(A[pk]['pred_sql'])
    sh = shape(p, g)
    if sh == '对': C['对'] += 1; continue
    gk, pk_ = g == gp, p == pp
    inh = ('该换没换' if (not gk and pk_) else '该留没留' if (gk and not pk_) else '都换但换错' if (not gk and not pk_) else
           ('都留·上一轮投影已错' if pp != gp else '都留·其他'))
    C[inh] += 1; C[inh, sh] += 1; C['形态', sh] += 1
    EX[inh].append((A[pk]['question'], A[k]['question'], A[k]['pred_sql'], A[k]['gold']))
n = len(fo); err = n - C['对']
print(f'e055fp(train)追问 {n} 轮,投影错 {err}({100*err/n:.1f}%)')
for inh in ('该换没换', '该留没留', '都换但换错', '都留·上一轮投影已错', '都留·其他'):
    print(f'  {inh:<12} {C[inh]:>4}  形态: ' + ', '.join(f'{sh} {C[inh, sh]}' for sh in ('多列', '少列', '*(gold 是列名)', '列名(gold 是 *)', '聚合不同', '列不同', '解析失败') if C[inh, sh]))
random.seed(0)
for inh in ('该换没换', '该留没留', '都换但换错'):
    print(f'-- {inh} 样例')
    for pq, q, p, g in random.sample(EX[inh], min(6, len(EX[inh]))):
        print(f'   上:{pq}\n   本:{q}\n     P: {p}\n     G: {g}')
