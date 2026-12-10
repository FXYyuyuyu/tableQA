#!/usr/bin/env python3
"""e081 step 13: official six metrics for the verified configuration —
7-candidate pool (e054 dropped) + R1 intra-cluster form rule, picks assembled OUT-OF-FOLD."""
import json, re, sys, os
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from sklearn.model_selection import GroupKFold
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL = [0, 2, 3, 4, 5, 6, 7]; N = len(R)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
OUT = 'src/experiments/e081_contrastive'


def pick_cluster(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else None


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


dlgs = sorted({r['dialog_id'] for r in R})
gi = np.array([dlgs.index(r['dialog_id']) for r in R])
picks = {}
for tr, te in GroupKFold(n_splits=5).split(np.zeros(N), np.zeros(N), groups=gi):
    for i in te:
        r = R[i]; mem = pick_cluster(r)
        j = POOL[0] if mem is None else max(mem, key=lambda k: (float(SIGN @ form(r['cands'][k]['sql'])), -k))
        picks[(int(r['dialog_id']), r['turn_id'])] = r['cands'][j]['sql']

by = defaultdict(dict)
for (d, ti), s in picks.items(): by[d][ti] = s if (s or '').strip() else 'SELECT *'
p = f'{OUT}/pred_final.sql'
with open(p, 'w', encoding='utf-8') as f:
    for i in range(max(by) + 1):
        if i > 0: f.write('\n')
        for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')

Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
m = {}
for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
    Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
    rpt = f'{OUT}/dev_{tag}_final.txt'
    qm_em, qm = Example.evaluator.accuracy(p, dev, rpt, etype='all')
    im_em, im = _parse_im(rpt)
    m[f'QM-{tag.upper()}'] = 100*qm; m[f'IM-{tag.upper()}'] = 100*im
    m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
print('\n=== 7候选(去e054) + R1 簇内形式规则,折外 ===')
print('  QM-EM {QM-EM:.2f}  QM-TS {QM-TS:.2f}  QM-EX {QM-EX:.2f}  '
      'IM-EM {IM-EM:.2f}  IM-TS {IM-TS:.2f}  IM-EX {IM-EX:.2f}'.format(**m))
