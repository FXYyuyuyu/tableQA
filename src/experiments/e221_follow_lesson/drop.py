#!/usr/bin/env python3
"""e221 步骤 0f:不看对错,只看行为——追问轮相对本链上一轮 SQL,丢掉继承成分(WHERE 条件 / FROM 表 / 嵌套)的频率,基准 vs 注入,train vs dev;
并统计检索到的教训里"教保留"(丢了继承)与"教改动"(多沿用)的条数。"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, turns, retrieve, label_bank, prev_gold_map
RUNS = {'train': ('e216_e055fp_firstA', 'e218_e055fp_followbank'), 'dev': ('e215d_e055fp_lessonfirst', 'e218d_e055fp_followbank')}
B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl'); M = prev_gold_map()
def direction(x):
    k = (x['key'][0], int(x['key'][1])); P, G, W = comps(M.get((k[0], k[1] - 1))), comps(x['gold']), comps(x['wrong'])
    if x['ctx'] != 'ctx' or not P: return 'free'
    keep = any(((G[c] & P[c]) - W[c]) for c in ('SEL', 'FROM', 'WHERE', 'GROUP'))
    change = any(((W[c] & P[c]) - G[c]) for c in ('SEL', 'FROM', 'WHERE', 'GROUP'))
    return 'keep' if keep and not change else 'change' if change and not keep else 'both'
DIR = {tuple(x['key']): direction(x) for x in B}
for split, rs in RUNS.items():
    S = {}
    for r in rs:
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); S[(r, str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    C = Counter(); n = 0; D = Counter()
    for row in turns(split):
        k, db, pq, q = row[:4]
        if k[1] == 0: continue
        n += 1
        for x in retrieve(B, db, pq, q): D[DIR[tuple(x['key'])]] += 1
        for r in rs:
            P, Cc = comps(S.get((r, k[0], k[1] - 1), '')), comps(S.get((r, *k), ''))
            if not P or not Cc: continue
            if P['WHERE'] - Cc['WHERE']: C[(r, 'WHERE 丢条件')] += 1
            if P['FROM'] - Cc['FROM']: C[(r, 'FROM 丢表')] += 1
            if P['NEST'] and not Cc['NEST']: C[(r, '丢嵌套')] += 1
            if P['SEL'] != Cc['SEL']: C[(r, 'SEL 改投影')] += 1
    print(f'## {split}({n} 追问轮):检索到的教训方向 ' + ' / '.join(f'{d} {v}' for d, v in D.most_common()))
    for m in ('WHERE 丢条件', 'FROM 丢表', '丢嵌套', 'SEL 改投影'):
        print(f'   {m:<10} 基准 {100*C[(rs[0], m)]/n:5.1f}%  注入 {100*C[(rs[1], m)]/n:5.1f}%')
