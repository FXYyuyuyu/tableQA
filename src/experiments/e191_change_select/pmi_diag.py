#!/usr/bin/env python3
"""e191-2 诊断:按"正解组 vs 错组"的变化类型分组看变化点互信息 AUC——错组删掉了上一轮 WHERE 条件而正解保留(继承丢失)/
错组多加了条件 / 投影不同 / 其它。"""
import json, os, sys
import numpy as np
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src/experiments/e191_change_select']
from change_vote import comps


def kind(p_ok, p_bad):
    a, b, pa, pb = comps(p_ok['c']), comps(p_bad['c']), comps(p_ok['p_own']), comps(p_bad['p_own'])
    if None in (a, b, pa, pb) or any('setop' in x for x in (a, b, pa, pb)): return '无法解析'
    lost_bad = pb['where'] - b['where']; lost_ok = pa['where'] - a['where']
    if lost_bad and not lost_ok: return '错组删了上一轮条件(继承丢失)'
    if (b['where'] - pb['where']) and not (a['where'] - pa['where']): return '错组多加条件'
    if a['sel'] != b['sel'] and a['where'] == b['where']: return '只投影不同'
    return '其它'


R = defaultdict(list)
for l in open('src/experiments/e191_change_select/pmi_train.jsonl', encoding='utf-8'):
    r = json.loads(l)
    if r.get('pmi_own') is not None: R[tuple(r['key'])].append(r)
P = defaultdict(lambda: defaultdict(list))
for k, gs in R.items():
    for p in gs:
        if not p['ok']: continue
        for q in gs:
            if q['ok']: continue
            t = kind(p, q)
            for V in ('pmi_own', 'raw_own'): P[t][V].append(p[V] - q[V])
for t, d in sorted(P.items(), key=lambda x: -len(x[1]['pmi_own'])):
    print(f'{t:<20} 对数 {len(d["pmi_own"]):>4}  AUC pmi_own {np.mean([(x > 0) + 0.5 * (x == 0) for x in d["pmi_own"]]):.3f} / '
          f'raw_own {np.mean([(x > 0) + 0.5 * (x == 0) for x in d["raw_own"]]):.3f}')
