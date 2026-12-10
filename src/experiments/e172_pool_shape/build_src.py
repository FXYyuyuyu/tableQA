#!/usr/bin/env python3
"""e172:池选上一轮答案 → json(键 = 库 \\x1f 截至该轮的问句序列)。train = 简化数票 + H1b(e147 镜像池);dev = 现役部署(pred_e160_A,含 H1b)。"""
import json, os, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints']
import anatomy as A
from blocs import load
from h1_rule import rewrite as h1b
from mtsql.data.loader import load_dialogues
OUT = 'src/experiments/e172_pool_shape'
# train
keys, META, SQL, _ = A.load('train'); _, OK, SIG, FORM = load('train')
mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = load_dialogues('sparc', 'train')
M = {}
for k in keys:
    it = D[mids[int(k[0])]]['interaction']
    g = defaultdict(list)
    for n in A.NM:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    if g:
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n))); s = SQL[(r, k)]
    else: s = SQL[(A.NM[0], k)]
    s = h1b(s, it[k[1]]['utterance'], True) or s
    M[META[k]['db'] + '\x1f' + '\x1f'.join(t['utterance'] for t in it[:k[1] + 1])] = s
json.dump(M, open(f'{OUT}/pool_prev_train.json', 'w'), ensure_ascii=False)
# dev
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = r
lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
itl = iter(lines); Dv = load_dialogues('sparc', 'dev'); Md = {}
for i in range(max(by) + 1):
    if i > 0: next(itl)
    for j in sorted(by.get(i, {})):
        s = next(itl); it = Dv[i]['interaction']
        Md[by[i][j]['db_id'] + '\x1f' + '\x1f'.join(t['utterance'] for t in it[:j + 1])] = s
json.dump(Md, open(f'{OUT}/pool_prev_dev.json', 'w'), ensure_ascii=False)
print(len(M), len(Md))
