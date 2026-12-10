#!/usr/bin/env python3
"""e228 嵌套门 J5:本链第一遍在追问轮新加嵌套(上一轮无嵌套、本轮有)时,gold 是否嵌套、本链对错;按嵌套形式(IN 子查询 / NOT IN / 比较聚合 / FROM 子查询)与线索词分层。"""
import json, os, sys, re
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, labels
import sqlglot
from sqlglot import exp

def nest_kind(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if isinstance(a, (exp.Union, exp.Intersect, exp.Except)): return 'setop'
    for s in a.find_all(exp.Select):
        if s is a: continue
        p = s.parent
        while p is not None and isinstance(p, (exp.Subquery, exp.Paren)): p = p.parent
        if isinstance(p, exp.Not) or (isinstance(p, exp.In) and isinstance(p.parent, exp.Not)): return 'NOT IN'
        if isinstance(p, exp.In): return 'IN'
        if isinstance(p, (exp.GT, exp.LT, exp.GTE, exp.LTE, exp.EQ, exp.NEQ)): return '比较'
        if isinstance(p, (exp.From, exp.Join)): return 'FROM 子查询'
        return '其他'
    return None

for split, run in (('train', 'e216_e055fp_firstA'), ('dev', 'e215d_e055fp_lessonfirst')):
    la, _ = labels(split)
    T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    C = Counter()
    for (d, j), t in T.items():
        if j == 0 or (d, j - 1) not in T: continue
        P, M, G = comps(T[(d, j - 1)]['pred_sql']), comps(t['pred_sql']), comps(t['gold'])
        if not (P and M and G): continue
        if M['NEST'] and not P['NEST']:
            k = nest_kind(t['pred_sql']) or '?'
            C[(k, 'gold嵌套' if G['NEST'] else 'gold不嵌套', '对' if la((d, j)) else '错')] += 1
    print(f'## {split}:本链追问新加嵌套 {sum(C.values())} 轮(形式, gold, 本链对错)')
    for k in sorted({x[0] for x in C}):
        row = {x[1:]: v for x, v in C.items() if x[0] == k}
        print(f'   {k:<10} gold不嵌套:对 {row.get(("gold不嵌套","对"),0)} 错 {row.get(("gold不嵌套","错"),0)} | gold嵌套:对 {row.get(("gold嵌套","对"),0)} 错 {row.get(("gold嵌套","错"),0)}')
