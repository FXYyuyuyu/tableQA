#!/usr/bin/env python3
"""e324 步骤 0d:投影类错误(SELECT 不同)细分，上一轮投票对的追问轮:
 漏带旧列 = gold 保留上一轮 gold 的投影项而胜者没保留;多带旧列 = 反之;聚合不同 = 聚合函数/COUNT 口径不同;换列 = 其他。"""
import json, os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']; sys.path.insert(0, 'src/experiments/e324_result_ref')
import sel as S
from clause_diag import parts
AGG = re.compile(r'\b(count|sum|avg|min|max)\s*\(')
for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    W = [S.select(t, prune=False, use_route=False) for t in T]; q = [bool(w['ok']) for w in W]
    key = {(t['did'], t['tid']): i for i, t in enumerate(T)}; c = Counter()
    for i, t in enumerate(T):
        if t['tid'] == 0 or q[i]: continue
        pi = key[(t['did'], t['tid'] - 1)]
        g, p, gp = parts(t['gold']), parts(W[i]['sql']), parts(T[pi]['gold'])
        if not g or not p or not gp or 'compound' in g or 'compound' in p or 'compound' in gp or g['sel'] == p['sel']: continue
        c['投影错'] += 1
        if not q[pi]: c['上一轮错(级联)'] += 1; continue
        keep = (g['sel'] & gp['sel']) - p['sel']; extra = (p['sel'] & gp['sel']) - g['sel']
        if keep: k = '漏带旧列'
        elif extra: k = '多带旧列'
        elif {bool(AGG.search(x)) for x in g['sel']} != {bool(AGG.search(x)) for x in p['sel']} or any('count' in x for x in g['sel'] ^ p['sel']): k = '聚合/计数口径'
        elif len(g['sel']) != len(p['sel']): k = '列数不同(非旧列)'
        else: k = '换列'
        c[k] += 1
    print(ds, dict(c))
