#!/usr/bin/env python3
"""e275:J1 在 train 候选上 EM 改对 / 改错的例子,找区分条件(被删表是否 FROM 主表、问句是否提到被删表实体等)。"""
import json, os, sys, re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e275_em_canon']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import rules as RU
import sqlglot
from sqlglot import exp


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s, g, db = a
    try: return bool(Evaluator().eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
    except Exception: return False


def tabs(sql):
    try: return sorted({t.name.lower() for t in sqlglot.parse_one(sql.replace('"', "'"), read='sqlite').find_all(exp.Table)})
    except Exception: return []


T = json.load(open('src/experiments/e273_select_train/cache_train.json'))
items = []
for t in T:
    for c in t['cands']:
        if c['sql']:
            n = RU.j1(c['sql'], t['db'])
            if n: items.append((t, c['sql'], n))
jobs = sorted({(s, t['gold'], t['db']) for t, s, n in items} | {(n, t['gold'], t['db']) for t, s, n in items})
with ProcessPoolExecutor(20) as ex: EM = dict(zip(jobs, ex.map(emj, jobs, chunksize=4)))
seen = set()
for t, s, n in items:
    a, b = EM[(s, t['gold'], t['db'])], EM[(n, t['gold'], t['db'])]
    if a == b or (s, n) in seen: continue
    seen.add((s, n)); removed = sorted(set(tabs(s)) - set(tabs(n)))
    qm = any(w.rstrip('s') in t['q'].lower() for r in removed for w in r.split('_') if len(w) > 2)
    print(f'[{"改对" if b else "改错"}] 删 {removed} 问句提到={qm} | {t["q"]}\n   原: {s}\n   新: {n}\n   gold: {t["gold"]}')
