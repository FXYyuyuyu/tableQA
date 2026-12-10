#!/usr/bin/env python3
"""e158-C:H1b 后处理施加于现役部署最终 SQL(pred_e154_X.sql),官方六指标 + 逐轮 TS 对比 + 对话级 bootstrap + 四门。dev 只跑一次。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints']
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
from t2sql.genutil import ex_correct
from h1_rule import rewrite

OUT = 'src/experiments/e158_calibration_hints/out'; os.makedirs(OUT, exist_ok=True)
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e154_ts_hedge/out/pred_e154_X.sql', encoding='utf-8')]
it = iter(lines); base = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): base.append(next(it))
assert len(base) == len(R)
new = []
for r, s in zip(R, base):
    w = rewrite(s, r['question'], True)
    new.append(w or s)
ch = [q for q in range(len(R)) if new[q] != base[q]]
print(f'H1b 改写 {len(ch)} 轮')


def ts(a):
    s, g, db = a
    try: return int(bool(ex_correct(s, g, db)))
    except Exception: return 0


with ProcessPoolExecutor(max_workers=16) as ex:
    tb = dict(zip(ch, ex.map(ts, [(base[q], R[q]['gold'], R[q]['db_id']) for q in ch])))
    tn = dict(zip(ch, ex.map(ts, [(new[q], R[q]['gold'], R[q]['db_id']) for q in ch])))
for q in ch:
    tag = '修好' if tn[q] > tb[q] else ('改坏' if tn[q] < tb[q] else '不变')
    print(f'  [{tag}] {R[q]["question"][:70]}\n        原 {base[q][:120]}\n        新 {new[q][:120]}\n      gold {R[q]["gold"][:120]}')
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')


def official(sqls, tag):
    by2 = defaultdict(dict)
    for r, s in zip(R, sqls): by2[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by2) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by2.get(i, {})): f.write(by2[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100 * qm; m[f'IM-{t.upper()}'] = 100 * im; m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    return m


cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
mb, mn = official(base, 'X'), official(new, 'X_H1b')
print('\n配置            ' + ' '.join(f'{c:>7s}' for c in cols))
print('X(现役)       ' + ' '.join(f'{mb[c]:7.2f}' for c in cols))
print('X + H1b        ' + ' '.join(f'{mn[c]:7.2f}' for c in cols))
v0 = np.zeros(len(R)); v1 = np.zeros(len(R))
for q in ch: v0[q], v1[q] = tb[q], tn[q]
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
d = v1 - v0; byd = defaultdict(list)
for q in range(len(R)): byd[DID[q]].append(d[q])
rng = np.random.RandomState(0); o = []
for _ in range(2000):
    smp = rng.choice(uq, len(uq), replace=True)
    o.append(100 * sum(sum(byd[x]) for x in smp) / sum(len(byd[x]) for x in smp))
o = np.array(o); win = int(((v1 == 1) & (v0 == 0)).sum()); loss = int(((v1 == 0) & (v0 == 1)).sum())
g = {'G1 ≥+0.25': mn['QM-TS'] - mb['QM-TS'] >= 0.25, 'G2 赢>输': win > loss, 'G3 IM-TS 不降': mn['IM-TS'] >= mb['IM-TS'], 'G4 P≥90%': (o > 0).mean() >= 0.90}
print(f'\n赢/输 {win}/{loss}  95%CI [{np.percentile(o,2.5):+.2f},{np.percentile(o,97.5):+.2f}]  P(Δ>0)={100*(o>0).mean():.1f}%')
print('  '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in g.items()))
