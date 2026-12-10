#!/usr/bin/env python3
"""e081 step 8: OFFICIAL six metrics for the 5-candidate pool (drop e054/e056/e057),
side by side with the deployed 8-candidate stack. Same exec-consensus rule, same R1/R2 repair."""
import json, os, sys
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
OUT = 'src/experiments/e081_contrastive'


def picks_for(idx):
    idx = sorted(idx); out = {}
    for r in R:
        g = defaultdict(list)
        for i in idx:
            if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
        p = min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else idx[0]
        out[(int(r['dialog_id']), r['turn_id'])] = r['cands'][p]['sql']
    return out


def write(picks, path):
    by = defaultdict(dict)
    for (d, ti), s in picks.items(): by[d][ti] = s if (s or '').strip() else 'SELECT *'
    with open(path, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')


Example.configuration('sparc')
dev = load_dialogues('sparc', 'dev')
POOLS = [('8 候选(现部署)', list(range(8))),
         ('7 候选(去 e054)', [0, 2, 3, 4, 5, 6, 7]),
         ('5 候选(去 e054/e056/e057)', [0, 4, 5, 6, 7])]
res = {}
for nm, idx in POOLS:
    p = f'{OUT}/pred_pool{len(idx)}.sql'; write(picks_for(idx), p)
    m = {}
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        rpt = f'{OUT}/dev_{tag}_pool{len(idx)}.txt'
        qm_em, qm = Example.evaluator.accuracy(p, dev, rpt, etype='all')
        im_em, im = _parse_im(rpt)
        m[f'QM-{tag.upper()}'] = 100*qm; m[f'IM-{tag.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    res[nm] = m
    print(f'{nm} done', flush=True)

cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 官方评测器六指标(SParC dev 全量,单一 Qwen3-8B,免训练,因果口径)===')
print(f'{"池子":30s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, m in res.items():
    print(f'{nm:30s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
b = res['8 候选(现部署)']
print(f'\n{"相对现部署的差":30s} ' + ' '*0)
for nm, m in res.items():
    if nm == '8 候选(现部署)': continue
    print(f'{nm:30s} ' + ' '.join(f'{m[c]-b[c]:+7.2f}' for c in cols))
