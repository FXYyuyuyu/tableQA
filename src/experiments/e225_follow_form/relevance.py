#!/usr/bin/env python3
"""e225 诊断:检索到的追问经验对当前轮"有没有信息"——经验的正确改动模式(其上一轮 gold → 其本轮 gold 的成分改动类别)
与当前轮真实改动模式(上一轮 gold → 本轮 gold)一致的比例,train vs dev;对照:随机抽 3 条经验的一致率(基率)。
按成分(SEL/FROM/WHERE/GROUP/ORDER/NEST)与整体(全部成分一致)报;检索 = e218/F3 同款(上一问 + 本问词元 Jaccard,他库)。"""
import json, os, re, sys, random
import numpy as np
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, label_bank, prev_gold_map, retrieve
from mtsql.data.loader import load_dialogues

def cls(p, q):
    if isinstance(p, frozenset):
        if p == q: return 'keep' if p else '-'
        if not p: return 'add'
        if not q: return 'drop'
        if p < q: return 'extend'
        if q < p: return 'shrink'
        return 'partial' if p & q else 'replace'
    if p == q: return 'keep' if p else '-'
    return 'add' if not p else ('drop' if not q else 'replace')
C = ('SEL', 'FROM', 'WHERE', 'GROUP', 'ORDER', 'NEST')
def pattern(prev, cur):
    P, G = comps(prev), comps(cur)
    if not (P and G): return None
    return tuple(cls(P[c], G[c]) for c in C)

B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl'); M = prev_gold_map()
for x in B:
    k = (x['key'][0], int(x['key'][1])); x['pat'] = pattern(M.get((k[0], k[1] - 1)), x['gold'])
mirror = set(json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')))
rng = random.Random(0)
for split in ('train', 'dev'):
    D = load_dialogues('sparc', split)
    if split == 'train': D = [d for i, d in enumerate(D) if i in mirror]
    hit = defaultdict(list); base = defaultdict(list)
    for d in D:
        it = d['interaction']; db = d['database_id']
        for j in range(1, len(it)):
            tp = pattern(it[j - 1]['query'], it[j]['query'])
            if tp is None: continue
            top = [x for x in retrieve(B, db, it[j - 1]['utterance'], it[j]['utterance']) if x['pat']]
            rnd = [x for x in rng.sample(B, 6) if x['db'] != db and x['pat']][:3]
            for name, L, H in (('检索', top, hit), ('随机', rnd, base)):
                for ci, c in enumerate(C): H[c].append(np.mean([x['pat'][ci] == tp[ci] for x in L]) if L else 0)
                H['整体'].append(np.mean([x['pat'] == tp for x in L]) if L else 0)
    print(f'## {split}:{len(hit["整体"])} 个追问轮;经验改动模式与当前轮真实改动一致率(检索 / 随机基率)')
    print('   ' + ' / '.join(f'{c} {100*np.mean(hit[c]):.1f}/{100*np.mean(base[c]):.1f}' for c in list(C) + ['整体']))
