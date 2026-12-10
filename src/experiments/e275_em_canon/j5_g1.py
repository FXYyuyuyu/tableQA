#!/usr/bin/env python3
"""e275 G1 J5:train 候选(e273 复刻池 8 链)开火数、EM 改对 / 改错、原库执行(官方语义)改对 / 改错;dev 现役最终提交上开火数(TS 只在 dev 一次)。"""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e275_em_canon', 'src/experiments/e273_select_train']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import rules as RU
from sel import jtrain


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s, g, db = a
    try: return bool(Evaluator().eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
    except Exception: return False


T = json.load(open('src/experiments/e273_select_train/cache_train.json'))
items = [(t, c['sql'], RU.g1(c['sql'], t['db'])) for t in T for c in t['cands'] if c['sql']]
items = [(t, s, n) for t, s, n in items if n]
jobs = sorted({(s, t['gold'], t['db']) for t, s, n in items} | {(n, t['gold'], t['db']) for t, s, n in items})
with ProcessPoolExecutor(20) as ex: EM = dict(zip(jobs, ex.map(emj, jobs, chunksize=4)))
with ProcessPoolExecutor(20) as ex: EXA = dict(zip(jobs, ex.map(jtrain, jobs, chunksize=4)))
for nm, M in (('EM', EM), ('原库执行(官方语义)', EXA)):
    c = Counter()
    for t, s, n in items:
        a, b = M[(s, t['gold'], t['db'])], M[(n, t['gold'], t['db'])]
        c['改对' if b and not a else '改错' if a and not b else '都对' if a else '都错'] += 1
    print(f'train 候选 G1 开火 {len(items)}:{nm} {dict(c)}')
