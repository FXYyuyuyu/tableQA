#!/usr/bin/env python3
"""e221 步骤 0c:e218 追问注入的改对 / 改错轮,注入版 SQL 与基准版 SQL 的差异成分(AST)、与上一轮(本链)SQL 的关系。"""
import json, sys, os
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, turns, labels
RUNS = {'train': ('e216_e055fp_firstA', 'e218_e055fp_followbank'), 'dev': ('e215d_e055fp_lessonfirst', 'e218d_e055fp_followbank')}
for split, (ra, rb) in RUNS.items():
    S = {}
    for r in (ra, rb):
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); S[(r, str(t['dialog_id']), int(t['turn_id']))] = (t['pred_sql'] or '', t['gold'])
    la, lb = labels(split)
    for kind in ('改对', '改错'):
        C = Counter(); keep = Counter(); n = 0
        for row in turns(split):
            k = row[0]
            if k[1] == 0: continue
            a, b = la(k), lb(k)
            if a is None or b is None or (kind == '改对' and not (b and not a)) or (kind == '改错' and not (a and not b)): continue
            A, Bq = comps(S[(ra, *k)][0]), comps(S[(rb, *k)][0])
            pa, pb = comps(S[(ra, k[0], k[1] - 1)][0]), comps(S[(rb, k[0], k[1] - 1)][0])
            if not A or not Bq: C['解析失败'] += 1; n += 1; continue
            n += 1
            for c in A:
                if A[c] != Bq[c]:
                    C[c] += 1
                    if pb and Bq[c] == pb[c]: keep[c + ':注入版=沿用本链上一轮'] += 1
                    if pa and A[c] == pa[c]: keep[c + ':基准版=沿用本链上一轮'] += 1
            if S[(ra, k[0], k[1] - 1)][0] != S[(rb, k[0], k[1] - 1)][0]: C['(上一轮 SQL 已不同)'] += 1
        print(f'## {split} {kind} {n} 轮:' + ' / '.join(f'{c} {v}' for c, v in C.most_common()))
        print('     ' + ' / '.join(f'{c} {v}' for c, v in keep.most_common(8)))
