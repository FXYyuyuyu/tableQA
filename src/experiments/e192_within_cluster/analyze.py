#!/usr/bin/env python3
"""e192 分析:train 用造库标签(只在区分开的写法对上),dev 用官方 TS 标签。
报:标签不同的写法对上分数 AUC(首轮 / 追问);"取最高分写法"vs 现役代表(写法先验)的 赢 / 输。用法:python analyze.py train|dev"""
import json, os, sys
import numpy as np
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
from upper import load
split = sys.argv[1]; lab = 'fz_ok' if split == 'train' else 'ts_ok'
keys, OK, SIG, FORM, META, SQ, pool = load(split)
SC = {}
for l in open(f'src/experiments/e192_within_cluster/scores_{split}.jsonl', encoding='utf-8'):
    r = json.loads(l); SC[(tuple(r['key']), r['text'])] = r['score']
P = defaultdict(list); w = l = fire = 0; wt = defaultdict(int)
for line in open(f'src/experiments/e192_within_cluster/labels_{split}.jsonl', encoding='utf-8'):
    it = json.loads(line)
    if it[lab] is None or not it['cluster_ok']: continue
    k = (it['key'][0], int(it['key'][1])); kk = tuple(it['key']); L = it[lab]
    if len(set(L.values())) < 2: continue
    t = '首轮' if k[1] == 0 else '追问'
    for a in it['texts']:
        for b in it['texts']:
            if L[a] and not L[b] and SC.get((kk, a)) is not None and SC.get((kk, b)) is not None:
                P[t].append(SC[(kk, a)] - SC[(kk, b)]); P['全部'].append(SC[(kk, a)] - SC[(kk, b)])
    mem = it['members']
    cur = max(((x, n) for x, ns in mem.items() for n in ns), key=lambda xn: (FORM[(xn[1], k)], -pool.index(xn[1])))[0]
    sc = {x: SC.get((kk, x)) for x in it['texts'] if SC.get((kk, x)) is not None}
    if not sc: continue
    best = max(sc, key=sc.get)
    if best != cur:
        fire += 1; w += L[best] and not L[cur]; l += L[cur] and not L[best]
        wt[(t, 'w')] += L[best] and not L[cur]; wt[(t, 'l')] += L[cur] and not L[best]
print(f'## {split}(标签 {lab}):标签不同的写法对')
for t in ('全部', '首轮', '追问'):
    ds = P[t]
    if ds: print(f'   {t:<4} 对数 {len(ds):>4}  AUC {np.mean([(d > 0) + 0.5 * (d == 0) for d in ds]):.3f}')
print(f'   取最高分写法 vs 现役代表(标签有分歧的轮):改代表 {fire},改对 {w} / 改错 {l}(首轮 {wt[("首轮","w")]}/{wt[("首轮","l")]},追问 {wt[("追问","w")]}/{wt[("追问","l")]})')
