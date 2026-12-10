#!/usr/bin/env python3
"""e174-C J5:H1b 若在"写入历史前"应用,作用面有多大(e057+形状链,train 镜像 / dev)。按首轮 / 追问统计改写数与本轮改对 / 改错。"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e158_calibration_hints', 'src/experiments/e147_train_mirror']
import anatomy as A
from h1_rule import rewrite as h1b
from transform_probe import canon, run
from concurrent.futures import ProcessPoolExecutor
from mtsql.data.loader import load_dialogues
for split, rn in (('train', 'e160_shape'), ('dev', 'e160d_shape')):
    keys, META, _, _ = A.load(split)
    T = {}
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); T[(str(t['dialog_id']), int(t['turn_id']))] = t
    c = Counter(); jobs = []; rw = {}
    for k in keys:
        s = (T[k]['pred_sql'] or '').strip(); q = T[k]['question']
        n = h1b(s, q, True)
        if n and n != s:
            rw[k] = (s, n); jobs += [(s, META[k]['db']), (n, META[k]['db']), (META[k]['gold'], META[k]['db'])]
    with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, sorted(set(jobs)), chunksize=4))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    for k, (s, n) in rw.items():
        g = '首轮' if k[1] == 0 else '追问'
        c[(g, 'n')] += 1; a, b = ok(s, k), ok(n, k); c[(g, '改对')] += b and not a; c[(g, '改错')] += a and not b
    nf = sum(1 for k in keys if k[1] == 0)
    print(f'{split}({rn},原库口径):首轮改写 {c[("首轮","n")]}/{nf}(改对 {c[("首轮","改对")]} / 改错 {c[("首轮","改错")]});'
          f'追问改写 {c[("追问","n")]}(改对 {c[("追问","改对")]} / 改错 {c[("追问","改错")]})')
