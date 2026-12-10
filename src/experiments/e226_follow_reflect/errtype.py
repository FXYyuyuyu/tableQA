#!/usr/bin/env python3
"""e226 零 GPU:e055fp 追问错误类型 train vs dev。答错的追问轮分为:级联(本链上一轮已错)/ 上下文相关(差异成分与上一轮正确 SQL 有关,AST)/
与上下文无关(单问句式错误),后者再按差异成分分;另报值错(WHERE 常量不同而结构相同)占比。"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, context_label, labels
import sqlglot
from sqlglot import exp

def consts(sql):
    try: return sorted(l.this.lower() for l in sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite').find_all(exp.Literal))
    except Exception: return None

RUNS = {'train': 'e216_e055fp_firstA', 'dev': 'e215d_e055fp_lessonfirst'}
for split, run in RUNS.items():
    la, _ = labels(split)
    T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'))}
    C = Counter(); comp = Counter(); n = 0
    for (d, j), t in T.items():
        if j == 0 or la((d, j)) is None: continue
        n += 1
        if la((d, j)): continue
        if not la((d, j - 1)): C['级联(上一轮已错)'] += 1; continue
        lab, diff, ctx = context_label(T[(d, j - 1)]['gold'], t['gold'], t['pred_sql'])
        if lab == 'ctx': C['上下文相关'] += 1; comp.update('ctx:' + c for c in ctx)
        elif lab == 'free':
            G, W = comps(t['gold']), comps(t['pred_sql'])
            if diff == ['WHERE'] and consts(t['gold']) != consts(t['pred_sql']) and len(G['WHERE']) == len(W['WHERE']): C['与上下文无关:取值'] += 1
            else: C['与上下文无关:结构/链接'] += 1; comp.update('free:' + c for c in diff)
        else: C['无结构差异(行序/写法/判对口径)'] += 1
    w = sum(C.values())
    print(f'## {split}:追问 {n} 轮,答错 {w}({100*w/n:.1f}%)')
    for k, v in C.most_common(): print(f'   {k:<26} {v:>4}({100*v/w:.0f}%,占追问 {100*v/n:.1f}%)')
    print('   成分:' + ' / '.join(f'{k} {v}' for k, v in comp.most_common(10)))
