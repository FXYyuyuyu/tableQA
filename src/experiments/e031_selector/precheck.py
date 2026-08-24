#!/usr/bin/env python3
"""e031 PRECHECK (zero API): is the stack-vs-e014 selection signal learnable AT ALL?

The bar is brutal (recall>=80% AND false-switch<=5% to clear SOTA). Before a 40-min train run to
get labels, measure the UPPER BOUND: fit a selector on the DEV disagreement region itself
(in-sample = cheating) and cross-validate. If even the cheating fit cannot separate only_stack from
only_e14, no train-transferred selector will — stop. If it can, the train run is justified.

Disagreement region = turns where the deployed stack (e017+R1R2) and e014 differ in correctness.
Label y=1 iff e14 is the correct one (should switch), 0 iff stack is correct.
Features: per-candidate features(e024) for BOTH sides + cross-candidate deltas (exec status/rows,
response length, table/predicate overlap, denotation agreement).

GATE: in-sample AUC >= 0.75 AND 5-fold CV AUC >= 0.65 -> train run justified; else selector dead.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))

from mine import features, train_logreg, auc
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


def main():
    A = load('src/runs/e017_think_qwen')
    E = load('src/runs/e014_iso_reason_qwen')
    keys = sorted(set(A) & set(E), key=lambda k: (int(k[0]), k[1]))

    feats, labels = [], []
    for k in keys:
        (ta, pa), (te, pe) = A[k], E[k]
        sstack = repaired(ta)
        cs = ex_correct(sstack, ta['gold'], ta['db_id'])
        ce = ex_correct(te['pred_sql'], te['gold'], te['db_id'])
        if cs == ce:
            continue                       # not a disagreement turn
        fa = features(ta, pa)              # stack candidate features
        fe = features(te, pe)              # e14 candidate features
        row = {}
        for kk, v in fa.items():
            row[f'A:{kk}'] = v
        for kk, v in fe.items():
            row[f'E:{kk}'] = v
            row[f'D:{kk}'] = fe[kk] - fa.get(kk, 0)
        # cross-candidate: response-length ratio, table/pred count deltas already in D
        feats.append(row)
        labels.append(1 if ce else 0)     # 1 = should switch to e14

    fkeys = sorted(feats[0])
    X = np.array([[f[k] for k in fkeys] for f in feats])
    y = np.array(labels, dtype=float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd
    n = len(y)
    print(f'disagreement turns: {n}  (switch-to-e14 label rate {y.mean():.2f})')

    # in-sample (upper bound)
    w, b = train_logreg(Xn, y)
    ins = auc(Xn @ w + b, y)
    print(f'IN-SAMPLE AUC (cheating upper bound): {ins:.3f}')

    # 5-fold CV
    rng = np.random.RandomState(42)
    idx = rng.permutation(n)
    folds = np.array_split(idx, 5)
    cv_scores = np.zeros(n)
    for i in range(5):
        te_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != i])
        wi, bi = train_logreg(Xn[tr_idx], y[tr_idx])
        cv_scores[te_idx] = Xn[te_idx] @ wi + bi
    cv = auc(cv_scores, y)
    print(f'5-FOLD CV AUC (realistic transfer proxy): {cv:.3f}')

    # at the CV operating threshold, what recall/false-switch is achievable?
    order = np.argsort(-cv_scores)
    best = None
    for topk in range(5, n):
        sw = set(order[:topk].tolist())
        gained = sum(y[i] for i in sw)              # true e14-wins caught
        broken = sum(1 - y[i] for i in sw)          # stack-rights broken
        net = gained - broken
        if best is None or net > best[0]:
            best = (net, topk, gained, broken)
    net, topk, g, brk = best
    print(f'\nbest CV operating point: switch top-{topk} -> gain {int(g)}, break {int(brk)}, '
          f'NET {int(net):+d} turns (need +81 for SOTA)')
    print(f'  => deployed 66.00 + {100*net/1203:+.2f}pp = {66.00 + 100*net/1203:.2f}%')

    g1 = ins >= 0.75
    g2 = cv >= 0.65
    print(f'\nGATE in-sample>=0.75: {"PASS" if g1 else "FAIL"} ({ins:.3f}) | '
          f'CV>=0.65: {"PASS" if g2 else "FAIL"} ({cv:.3f})')
    print(f'-> {"train run JUSTIFIED" if g1 and g2 else "selector signal too weak; do NOT spend the train run"}')


if __name__ == '__main__':
    main()
