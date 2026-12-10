#!/usr/bin/env python3
"""e179-A7:池内 8 条现役链逐轮答案 → json(键 = 库 \\x1f 截至该轮的问句序列;值 = 8 条 SQL)。
供门控链在追问轮计算"上一轮与本链答案相同的池内链数"。现役链不依赖 A 链,部署时可逐轮并行运行。"""
import json, os, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy']
import anatomy as A
from mtsql.data.loader import load_dialogues
OUT = 'src/experiments/e179_ref_objects'
keys, META, SQL, _ = A.load('train')
mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = load_dialogues('sparc', 'train')
M = {}
for k in keys:
    it = D[mids[int(k[0])]]['interaction']
    M[META[k]['db'] + '\x1f' + '\x1f'.join(t['utterance'] for t in it[:k[1] + 1])] = [SQL[(n, k)] for n in A.NM]
json.dump(M, open(f'{OUT}/pool_map_train.json', 'w'), ensure_ascii=False)
keys, META, SQL, _ = A.load('dev')
Dv = load_dialogues('sparc', 'dev'); Md = {}
for k in keys:
    it = Dv[int(k[0])]['interaction']
    Md[META[k]['db'] + '\x1f' + '\x1f'.join(t['utterance'] for t in it[:k[1] + 1])] = [SQL[(n, k)] for n in A.NM]
json.dump(Md, open(f'{OUT}/pool_map_dev.json', 'w'), ensure_ascii=False)
print(len(M), len(Md))
