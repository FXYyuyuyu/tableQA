#!/usr/bin/env python3
"""e221 步骤 0b:追问检索的相似度在 train / dev 上的分布,以及按 top-1 相似度分层的改对 / 改错;并核对 train 检索结果是否近乎同题(不同库)。"""
import json, re, sys, os
import numpy as np
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import label_bank, turns, labels
B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl')
for split in ('train', 'dev'):
    la, lb = labels(split); S = defaultdict(lambda: [0, 0, 0]); sims = []; same_q = 0; n = 0
    for row in turns(split):
        k, db, pq, q = row[:4]
        if k[1] == 0: continue
        a, b = la(k), lb(k)
        if a is None or b is None: continue
        key = set(re.findall(r'[a-z0-9]+', (pq + ' ' + q).lower()))
        sc = sorted(((len(key & x['_t']) / max(len(key | x['_t']), 1), x) for x in B if x['db'] != db), key=lambda z: -z[0])[:3]
        s1 = sc[0][0]; sims.append(s1); n += 1
        same_q += any(' '.join(x['q'].lower().split()) == ' '.join(q.lower().split()) for _, x in sc)
        tier = '≥0.6' if s1 >= .6 else '0.4–0.6' if s1 >= .4 else '0.25–0.4' if s1 >= .25 else '<0.25'
        s = S[tier]; s[0] += 1; s[1] += (b and not a); s[2] += (a and not b)
    print(f'## {split}:top-1 Jaccard 中位 {np.median(sims):.3f} 均值 {np.mean(sims):.3f};检索结果含与本轮完全同句的问题 {same_q}/{n}({100*same_q/n:.1f}%)')
    for t in ('≥0.6', '0.4–0.6', '0.25–0.4', '<0.25'):
        m, w, l = S[t]; print(f'   top-1 {t:<9} 轮 {m:>4}  改对 {w:>3} / 改错 {l:>3}  净 {w - l:+d}')
