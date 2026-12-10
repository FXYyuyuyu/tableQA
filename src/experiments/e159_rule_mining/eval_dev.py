#!/usr/bin/env python3
"""e159-C:train 挖出的规则集在 dev 上一次性检验(施加于现役部署最终 SQL = pred_e154_X.sql)。
A:问句含最高级词 → 删只用于排序的聚合(替代 H1b);B:追问轮、问句含 each/per 或无最高级无数字 → SELECT 只有聚合时补分组键。
报:X / X+H1b(参照)/ X+A / X+A+B 的官方六指标;X+A、X+A+B 相对 X 与相对 X+H1b 的胜负、bootstrap、四门。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e159_rule_mining', 'src/experiments/e158_calibration_hints', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
from t2sql.genutil import ex_correct
from mine import op_drop_orderagg, op_add_groupkey, CUES, P
from h1_rule import rewrite as h1b

OUT = 'src/experiments/e159_rule_mining/out'; os.makedirs(OUT, exist_ok=True)
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e154_ts_hedge/out/pred_e154_X.sql', encoding='utf-8')]
it = iter(lines); X = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): X.append(next(it))


def apply(op, sql):
    t = P(sql)
    if t is None: return sql
    try:
        r = op(t.copy())
        return r.sql(dialect='sqlite') if r is not None else sql
    except Exception: return sql


def ruleA(s, r): return apply(op_drop_orderagg, s) if CUES['含最高级'](r['question']) else s
def ruleB(s, r):
    return apply(op_add_groupkey, s) if r['turn_id'] > 0 and CUES['each/per或无最高级无数字'](r['question']) else s


CFG = {'X+H1b': [h1b(s, r['question'], True) or s for s, r in zip(X, R)],
       'X+A': [ruleA(s, r) for s, r in zip(X, R)]}
CFG['X+A+B'] = [ruleB(s, r) for s, r in zip(CFG['X+A'], R)]
for k, v in CFG.items(): print(f'{k}: 改写 {sum(a != b for a, b in zip(X, v))} 轮')


def ts(a):
    s, g, db = a
    try: return int(bool(ex_correct(s, g, db)))
    except Exception: return 0


allsql = {(s, q) for v in [X] + list(CFG.values()) for q, s in enumerate(v)}
need = sorted({(s, q) for s, q in allsql if any(v[q] != X[q] for v in CFG.values())})
with ProcessPoolExecutor(max_workers=16) as ex:
    TS = dict(zip(need, ex.map(ts, [(s, R[q]['gold'], R[q]['db_id']) for s, q in need])))
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')


def official(sqls, tag):
    b2 = defaultdict(dict)
    for r, s in zip(R, sqls): b2[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(b2) + 1):
            if i > 0: f.write('\n')
            for j in sorted(b2.get(i, {})): f.write(b2[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100 * qm; m[f'IM-{t.upper()}'] = 100 * im; m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    return m


cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
M = {'X': official(X, 'X')}
for k, v in CFG.items(): M[k] = official(v, k.replace('+', '_'))
print('\n配置        ' + ' '.join(f'{c:>7s}' for c in cols))
for k, m in M.items(): print(f'{k:<11} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))


def vec(v):
    return np.array([TS[(v[q], q)] if v[q] != X[q] else -1 for q in range(len(R))])


def cmp(a, b, name):
    va, vb = CFG.get(a, X), CFG[b]
    diff = [q for q in range(len(R)) if va[q] != vb[q]]
    def t(v, q): return TS.get((v[q], q)) if (v[q], q) in TS else None
    base = {q: TS[(X[q], q)] if (X[q], q) in TS else None for q in diff}
    win = loss = 0; d = np.zeros(len(R))
    for q in diff:
        x = TS[(va[q], q)] if (va[q], q) in TS else None
        y = TS[(vb[q], q)] if (vb[q], q) in TS else None
        if x is None or y is None: continue
        d[q] = y - x; win += y > x; loss += y < x
    byd = defaultdict(list)
    for q in range(len(R)): byd[DID[q]].append(d[q])
    rng = np.random.RandomState(0); o = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(byd[x]) for x in smp) / sum(len(byd[x]) for x in smp))
    o = np.array(o); ma, mb = M[a], M[b]
    g = {'G1 ≥+0.25': mb['QM-TS'] - ma['QM-TS'] >= 0.25, 'G2 赢>输': win > loss, 'G3 IM-TS 不降': mb['IM-TS'] >= ma['IM-TS'], 'G4 P≥90%': (o > 0).mean() >= 0.90}
    print(f'\n[{name}] ' + ' '.join(f'{c} {mb[c]-ma[c]:+.2f}' for c in cols))
    print(f'  改变 {len(diff)} 轮  赢/输 {win}/{loss}  95%CI [{np.percentile(o,2.5):+.2f},{np.percentile(o,97.5):+.2f}]  P(Δ>0)={100*(o>0).mean():.1f}%')
    print('  ' + '  '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in g.items()))


# X 的逐轮 TS:改变过的轮都在 TS 里;需要 X 自身的判对
for q in range(len(R)):
    if any(v[q] != X[q] for v in CFG.values()) and (X[q], q) not in TS:
        TS[(X[q], q)] = ts((X[q], R[q]['gold'], R[q]['db_id']))
cmp('X', 'X+A', 'X+A − X')
cmp('X', 'X+A+B', 'X+A+B − X')
cmp('X+H1b', 'X+A+B', 'X+A+B − X+H1b(对现役最优)')
