#!/usr/bin/env python3
"""e324 步骤 0b:集合类错误(胜者与 gold 的 FROM/WHERE/GROUP/HAVING 不同)细分，只看上一轮投票对的追问轮(排除级联):
 漏继承 = gold 含上一轮 gold 的 WHERE 条件而胜者没有;多继承 = 胜者含上一轮的条件而 gold 没有;
 表不同 = 只有 FROM 表集合不同;其他。并打印 CoSQL 样例。"""
import json, os, sys, random
import numpy as np
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e324_result_ref'] ; sys.path.insert(0, 'src/experiments/e324_result_ref')
import sel as S
from clause_diag import parts, err_kind
random.seed(1)
for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    W = [S.select(t, prune=False, use_route=False) for t in T]; q = [bool(w['ok']) for w in W]
    key = {(t['did'], t['tid']): i for i, t in enumerate(T)}; c = Counter(); ex = []
    for i, t in enumerate(T):
        if t['tid'] == 0 or q[i]: continue
        pi = key[(t['did'], t['tid'] - 1)]
        if not q[pi]: continue
        g, p, gp = parts(t['gold']), parts(W[i]['sql']), parts(T[pi]['gold'])
        k = err_kind(p, g)
        if '集合' not in k: continue
        if 'compound' in gp: c['上一轮复合'] += 1; continue
        pw = gp['where']; miss = (g['where'] & pw) - p['where']; extra = (p['where'] & pw) - g['where']
        sub = ('漏继承' if miss else '') + ('多继承' if extra else '')
        if not sub: sub = '表不同' if p['from'] != g['from'] and p['where'] == g['where'] else ('分组/HAVING' if p['where'] == g['where'] else '新条件不同')
        c[sub] += 1; ex.append((sub, i, pi))
    n = sum(c.values()); print(f'== {ds}:上一轮对、本轮集合错 {n}:', ' '.join(f'{k} {v}' for k, v in c.most_common()))
    if ds == 'CoSQL':
        for sub, i, pi in random.sample(ex, 10):
            print(f'--- [{sub}] {T[i]["db"]}\n  上问 {T[pi]["q"][:120]}\n  上 gold {T[pi]["gold"][:150]}\n  本问 {T[i]["q"][:140]}\n  gold {T[i]["gold"][:150]}\n  胜者 {W[i]["sql"][:150]}')
