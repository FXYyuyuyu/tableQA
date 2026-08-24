#!/usr/bin/env python3
"""e031: build the LEAK-FREE selector — fit on TRAIN disagreements, apply to DEV. (zero API)

Train pair:  e024 (e017-think on train, +R1R2 repair) vs e031 (e014-config on train)
Dev pair:    e017 (+R1R2 repair)                      vs e014
Disagreement = the two configs differ in correctness (main-db denotation on train, test-suite on
dev). Label y=1 iff e14 is correct (should switch). Features = per-candidate e024 features (both
sides) + deltas. Logistic regression, no dev leakage.

Reports the REAL deployed net: apply selector to dev disagreements at the threshold picked on TRAIN,
score against the deployed stack (66.00). Compares to the CV proxy (+25 turns) and the oracle
ceiling (75.48).
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))

from mine import features, train_logreg, auc, main_db_correct
from audit import load_schema
from repair import repair_join, repair_value, full_support, train_join_support
from t2sql.genutil import ex_correct

SCH = load_schema('sparc')
TSUP = train_join_support('sparc', SCH)


def repaired(t):
    db, sql = t['db_id'], t['pred_sql']
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, SCH[db], full_support(db, SCH[db], TSUP))
    if s1:
        sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2:
        sql = s2
    return sql


def load(path):
    d, prev = {}, {}
    for l in open(f'{path}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l)
        d[(t['dialog_id'], t['turn_id'])] = (t, prev.get(t['dialog_id']))
        prev[t['dialog_id']] = t['pred_sql']
    return d


def build_xy(A, E, correctness):
    """correctness(sql, gold, db) -> bool. Returns feats, labels, keys for disagreement turns."""
    keys = sorted(set(A) & set(E), key=lambda k: (int(k[0]), k[1]))
    feats, labels, kk = [], [], []
    for k in keys:
        (ta, pa), (te, pe) = A[k], E[k]
        cs = correctness(repaired(ta), ta['gold'], ta['db_id'])
        ce = correctness(te['pred_sql'], te['gold'], te['db_id'])
        if cs == ce:
            continue
        fa, fe = features(ta, pa), features(te, pe)
        row = {}
        for key, v in fa.items():
            row[f'A:{key}'] = v
        for key, v in fe.items():
            row[f'E:{key}'] = v
            row[f'D:{key}'] = v - fa.get(key, 0)
        feats.append(row)
        labels.append(1 if ce else 0)
        kk.append(k)
    return feats, np.array(labels, float), kk


def maindb(sql, gold, db):
    r = main_db_correct(sql, gold, db)
    return bool(r)


def main():
    trA = load('src/runs/e024_train_mining')
    trE = load('src/runs/e031_e014_train')
    dvA = load('src/runs/e017_think_qwen')
    dvE = load('src/runs/e014_iso_reason_qwen')

    ftr, ytr, _ = build_xy(trA, trE, maindb)
    fdv, ydv, kdv = build_xy(dvA, dvE, ex_correct)
    fkeys = sorted(set(ftr[0]) & set(fdv[0]))
    Xtr = np.array([[f[k] for k in fkeys] for f in ftr])
    Xdv = np.array([[f[k] for k in fkeys] for f in fdv])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr, Xdv = (Xtr - mu) / sd, (Xdv - mu) / sd
    print(f'train disagreements {len(ytr)} (switch-rate {ytr.mean():.2f}); '
          f'dev disagreements {len(ydv)} (switch-rate {ydv.mean():.2f})')

    w, b = train_logreg(Xtr, ytr)
    dv_scores = Xdv @ w + b
    print(f'dev AUC (train-fit selector): {auc(dv_scores, ydv):.3f}  (CV proxy was 0.689)')

    # pick threshold on TRAIN to maximize train net, apply to dev
    tr_scores = Xtr @ w + b
    order_tr = np.argsort(-tr_scores)
    best_thr, best_net = None, -1e9
    for topk in range(1, len(ytr)):
        sw = order_tr[:topk]
        net = ytr[sw].sum() - (1 - ytr[sw]).sum()
        if net > best_net:
            best_net, best_thr = net, tr_scores[order_tr[topk - 1]]
    # apply that score threshold to dev
    sw = dv_scores >= best_thr
    gained = int(ydv[sw].sum())
    broken = int((1 - ydv[sw]).sum())
    net = gained - broken
    print(f'\nTRAIN-picked threshold applied to DEV:')
    print(f'  switch {int(sw.sum())} dev turns -> gain {gained}, break {broken}, NET {net:+d}')
    print(f'  deployed 66.00 + {100*net/1203:+.2f}pp = {66.00 + 100*net/1203:.2f}%')
    print(f'  (oracle ceiling 75.48; CV proxy +25=68.08; SOTA needs +81=72.73)')

    # also report the best ACHIEVABLE on dev (oracle threshold) for context
    order_dv = np.argsort(-dv_scores)
    bnet = max((ydv[order_dv[:k]].sum() - (1 - ydv[order_dv[:k]]).sum())
               for k in range(1, len(ydv)))
    print(f'  best dev threshold (oracle-picked) net {int(bnet):+d} = {66.00 + 100*bnet/1203:.2f}%')


if __name__ == '__main__':
    main()
