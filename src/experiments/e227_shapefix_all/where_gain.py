#!/usr/bin/env python3
"""e227 诊断:各链加形状修正后单链改对 / 改错的轮,池(e224sboth)在这些轮上本来对不对。"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from h1_rule import rewrite as h1b
from first_error import ts
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
def load(p):
    lines = [l.rstrip('\n') for l in open(p, encoding='utf-8')]; it = iter(lines); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]
sq = load('src/experiments/e224_follow_context/out/pred_e224sboth_X.sql')
with ProcessPoolExecutor(16) as ex: pool = list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(sq, R)], chunksize=8))
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
ok = lambda c, t: bool(CH[c]['ts'].get(str(t), False))
print(f'池 e224sboth 逐轮 TS {100*sum(pool)/len(pool):.2f}')
for a, b in (('e139_plan2', 'e227d_plan2_fix'), ('e139_e005', 'e227d_e005_fix'), ('e142_chainrw_bankv2', 'e227d_chainrw_bankv2_fix'),
             ('e139_edit', 'e227d_edit_fix'), ('e170d_shapefirst_vhfollow', 'e224d_e170_fix'), ('e137_bi_compedit', 'e224d_compedit_fix')):
    W = [t for t in range(len(R)) if ok(b, t) and not ok(a, t)]; L = [t for t in range(len(R)) if ok(a, t) and not ok(b, t)]
    print(f'{b:<26} 改对 {len(W):>3}(池已对 {sum(pool[t] for t in W)})  改错 {len(L):>3}(池已对 {sum(pool[t] for t in L)})')
