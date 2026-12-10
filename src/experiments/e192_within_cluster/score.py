#!/usr/bin/env python3
"""e192:给 labels_<split>.jsonl 里每个胜出簇的每种写法打分。首轮 = e189 V0;追问 = e191 变化格式(上一轮 = 简化数票选中)。
输出 scores_<split>.jsonl。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e189_noisy_channel', 'src/experiments/e191_change_select', 'src/experiments/e187_answer_type',
                'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
import score as S
import change_pmi as C
from ask import items
from upper import load

split = sys.argv[1]
keys, OK, SIG, FORM, META, SQ, pool = load(split)
Q = {k: (prev, q) for k, prev, q in items(split)}
rep = lambda mem, k: max(mem, key=lambda n: (FORM[(n, k)], -pool.index(n)))
win = {}
for k in keys:
    g = defaultdict(list)
    for n in pool:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    win[k] = rep(g[max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))], k) if g else pool[0]
its = [json.loads(l) for l in open(f'src/experiments/e192_within_cluster/labels_{split}.jsonl', encoding='utf-8')]
jobs = []
for it in its:
    k = (it['key'][0], int(it['key'][1])); prev, q = Q[k]
    for x in it['texts']:
        jobs.append((it['key'], x, k, prev, q, it['db']))
def one(j):
    key, x, k, prev, q, db = j
    try:
        if k[1] == 0:
            p, qq = S.prompt(db, prev, None, x, q); s = S.lp(p, qq)
        else:
            pk = (k[0], k[1] - 1); s = S.lp(C.prompt(db, prev, SQ[(win[pk], pk)], x), ' ' + q)
    except Exception: s = None
    return dict(key=key, text=x, score=s)
with open(f'src/experiments/e192_within_cluster/scores_{split}.jsonl', 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=24) as ex:
    for r in ex.map(one, jobs): f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('完成', len(jobs), flush=True)
