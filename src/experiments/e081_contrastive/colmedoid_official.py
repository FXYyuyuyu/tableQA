#!/usr/bin/env python3
"""e081 step 22: official six metrics for the column-name medoid + form tie-break rule,
on both the 8-candidate pool and the 7-candidate pool (e054 dropped)."""
import json, os, re, sys
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
OUT = 'src/experiments/e081_contrastive'
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def cols_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _EX[k]


def jac(a, b): return len(set(a) & set(b)) / max(len(set(a) | set(b)), 1) if (a or b) else 0.0


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def pick(r, pool, use_rule):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: return pool[0]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if not use_rule or len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: cols_of(r['cands'][i]['sql'], db) for i in mem}
    live = [i for i in mem if C[i] is not None]
    if len(live) < 2: return min(mem)
    def tot(i): return sum(jac(C[i], C[j]) for j in live if j != i)
    return max(live, key=lambda i: (tot(i), float(SIGN @ form(r['cands'][i]['sql'])), -i))


Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
CFG = [('8候选 + 朴素规则(现部署)', list(range(8)), False),
       ('8候选 + 列名medoid+形式', list(range(8)), True),
       ('7候选(去e054) + 朴素规则', [0, 2, 3, 4, 5, 6, 7], False),
       ('7候选(去e054) + 列名medoid+形式', [0, 2, 3, 4, 5, 6, 7], True)]
res = {}
for nm, pool, ur in CFG:
    by = defaultdict(dict)
    for r in R:
        by[int(r['dialog_id'])][r['turn_id']] = r['cands'][pick(r, pool, ur)]['sql'] or 'SELECT *'
    p = f'{OUT}/pred_cm_{len(pool)}_{int(ur)}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{tag}_cm.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{tag}_cm.txt')
        m[f'QM-{tag.upper()}'] = 100*qm; m[f'IM-{tag.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    res[nm] = m
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 官方六指标(SParC dev 全量,单一 Qwen3-8B,免训练,因果口径,无 gold)===')
print(f'{"配置":34s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, m in res.items():
    print(f'{nm:34s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
b = res['8候选 + 朴素规则(现部署)']
print(f'\n{"相对现部署":34s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, m in res.items():
    if nm.startswith('8候选 + 朴素'): continue
    print(f'{nm:34s} ' + ' '.join(f'{m[c]-b[c]:+7.2f}' for c in cols))
