#!/usr/bin/env python3
"""e323 步骤 1b:CoSQL / SParC dev 冻结池，按 gold 锚点类,投票答错轮的"过度继承"率:
胜者含上一轮提交 SQL 的组件、而 gold 没有(over);胜者缺 gold 有且上一轮提交也有的组件(under)。"""
import json, os, sys
import numpy as np
from collections import defaultdict, Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e323_anchor_infer']
import sel as S
from anchor_labels import label, comps
for name in ('cache_dev_e313b', 'cache_dev_e316cfz'):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    by = defaultdict(dict)
    for i, t in enumerate(T): by[t['did']][t['tid']] = i
    W = [S.select(t, prune=False, use_route=False) for t in T]
    st = defaultdict(Counter)
    for d, m in by.items():
        gs = [T[m[j]]['gold'] for j in sorted(m)]
        for j in sorted(m):
            if j == 0: continue
            i = m[j]; c, _ = label(gs, j); st[c]['n'] += 1
            if W[i]['ok']: continue
            w, g, p = comps(W[i]['sql']), comps(gs[j]), comps(W[m[j - 1]]['sql'])
            over = (w & p) - g; under = (g & p) - w
            st[c]['错'] += 1; st[c]['过度继承'] += bool(over); st[c]['继承不足'] += bool(under)
            st[c]['上轮提交错'] += not W[m[j - 1]]['ok']; st[c]['过度继承且上轮对'] += bool(over) and bool(W[m[j - 1]]['ok'])
    print('==', name)
    for c in ('上一轮', '更早轮', '无依赖'):
        s = st[c]; e = max(1, s['错'])
        print(f"  {c}: n {s['n']} 错 {s['错']} ({100*s['错']/s['n']:.1f}%) | 错中 过度继承 {100*s['过度继承']/e:.0f}% 继承不足 {100*s['继承不足']/e:.0f}% 上一轮提交已错 {100*s['上轮提交错']/e:.0f}% | 过度继承且上一轮对 {s['过度继承且上轮对']} 轮")
