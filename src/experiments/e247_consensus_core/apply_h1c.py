#!/usr/bin/env python3
"""把 H1c(可选 +C1n)应用到一份 dev 部署预测文件上(逐行,顺序与 cache 一致)。用法:apply_h1c.py <in.sql> <out.sql> [c1n]"""
import json, os, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e247_consensus_core', 'src/experiments/e158_calibration_hints']
sys.argv, _a = sys.argv[:1] + ['dev'], sys.argv
import h1c_pool as P
sys.argv = _a
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open(sys.argv[1], encoding='utf-8')]; it = iter(lines); out = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): out.append(next(it))
n1 = n2 = 0; new = []
for s, r in zip(out, R):
    c = P.h1c(s, r['question']) or s; n1 += c != s
    if len(sys.argv) > 3:
        d = P.c1n(c, r['question']) or c; n2 += d != c; c = d
    new.append(c)
b2 = defaultdict(dict)
for r, s in zip(R, new): b2[int(r['dialog_id'])][r['turn_id']] = s
with open(sys.argv[2], 'w', encoding='utf-8') as f:
    for i in range(max(b2) + 1):
        if i > 0: f.write('\n')
        for j in sorted(b2.get(i, {})): f.write(b2[i][j] + '\n')
print(f'H1c 改写 {n1} 轮;C1n 改写 {n2} 轮')
