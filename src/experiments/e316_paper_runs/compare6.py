#!/usr/bin/env python3
"""e316 副本(只多 NO_H1B 开关;无开关时与 e160 compare_h1.py 逐字等价)。两份部署预测(A=现役,B=新)各自叠加 H1b 后,官方六指标 + 逐轮 TS 胜负 + 对话级 bootstrap + 四门。
用法:python compare_h1.py <predA.sql> <predB.sql> <tag>"""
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
from h1_rule import rewrite as h1b

OUT = 'src/experiments/e316_paper_runs/out'; os.makedirs(OUT, exist_ok=True)
DS = os.environ.get('DS', 'sparc')                     # e220
R = [json.loads(l) for l in open(os.environ.get('CACHE', 'src/experiments/e081_contrastive/cache.jsonl'), encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None


def load(p):
    lines = [l.rstrip('\n') for l in open(p, encoding='utf-8')]; it = iter(lines); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    if os.environ.get('NO_H1B'): return out                     # e316:评测协议消融 —— 不在评测前叠加 H1b
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]


A, B = load(sys.argv[1]), load(sys.argv[2]); tag = sys.argv[3]


def ts(a):
    s, g, db = a
    try: return int(bool(ex_correct(s, g, db)))
    except Exception: return 0


diff = [q for q in range(len(R)) if A[q] != B[q]]
with ProcessPoolExecutor(max_workers=16) as ex:
    ta = dict(zip(diff, ex.map(ts, [(A[q], R[q]['gold'], R[q]['db_id']) for q in diff])))
    tb = dict(zip(diff, ex.map(ts, [(B[q], R[q]['gold'], R[q]['db_id']) for q in diff])))
Example.configuration(DS); dev = load_dialogues(DS, 'dev')


def official(sqls, t_):
    b2 = defaultdict(dict)
    for r, s in zip(R, sqls): b2[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{t_}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(b2) + 1):
            if i > 0: f.write('\n')
            for j in sorted(b2.get(i, {})): f.write(b2[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc' if dbd == 'database-testsuite' else DS), dbd))   # e220:CoSQL test-suite 只有原库,改用 SParC 扩充库
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{t_}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{t_}.txt')
        m[f'QM-{t.upper()}'] = 100 * qm; m[f'IM-{t.upper()}'] = 100 * im; m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    return m


cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
ma, mb = official(A, tag + '_A'), official(B, tag + '_B')
print('配置              ' + ' '.join(f'{c:>7s}' for c in cols))
print('A 现役 + H1b      ' + ' '.join(f'{ma[c]:7.2f}' for c in cols))
print('B 新   + H1b      ' + ' '.join(f'{mb[c]:7.2f}' for c in cols))
d = np.zeros(len(R))
for q in diff: d[q] = tb[q] - ta[q]
win = int((d > 0).sum()); loss = int((d < 0).sum())
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist())); byd = defaultdict(list)
for q in range(len(R)): byd[DID[q]].append(d[q])
rng = np.random.RandomState(0); o = []
for _ in range(2000):
    smp = rng.choice(uq, len(uq), replace=True)
    o.append(100 * sum(sum(byd[x]) for x in smp) / sum(len(byd[x]) for x in smp))
o = np.array(o)
g = {'G1 ≥+0.25': mb['QM-TS'] - ma['QM-TS'] >= 0.25, 'G2 赢>输': win > loss, 'G3 IM-TS 不降': mb['IM-TS'] >= ma['IM-TS'], 'G4 P≥90%': (o > 0).mean() >= 0.90}
print(f'\nΔ ' + ' '.join(f'{c} {mb[c]-ma[c]:+.2f}' for c in cols))
print(f'提交 SQL 改变 {len(diff)} 轮  赢/输 {win}/{loss}  95%CI [{np.percentile(o,2.5):+.2f},{np.percentile(o,97.5):+.2f}]  P(Δ>0)={100*(o>0).mean():.1f}%')
print('  '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in g.items()))
