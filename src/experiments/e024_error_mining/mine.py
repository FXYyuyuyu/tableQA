#!/usr/bin/env python3
"""e024: TRAIN-SET ERROR-PATTERN MINING (user framework, 2026-07-15).

Premise (established): the frozen model repeats its OWN systematic errors (50% model-specific).
Missing piece (the program's core negative result): instance-level prediction. The user's proposal:
learn it SUPERVISED from the model's own errors on the TRAINING set (labels are free — train has
gold), instead of the unsupervised triggers that all died (lexical lift~1, potentials AUC 0.5,
LLM self-check 16%).

Chain of three falsifiable steps, each gating the next:
  S1 SIMILARITY IN REPAIR-OUTCOME SPACE: label every train error with its pred→gold EDIT CLASS
     (join / projection / predicate-col / predicate-val / aggregate / group / order-limit —
     the minimal repair family that transforms pred into gold). Check the class distribution is
     STABLE between train and dev (same model, same stack). If distributions diverge, patterns
     don't transfer -> stop.
  S2 SUPERVISED TRIGGER: train P(wrong | observables) on train turns, evaluate AUC on dev turns.
     Observables only (no gold): question cues, turn position, predicted-SQL state, execution
     result, response-structure features. GATE: dev AUC >= 0.65 (all unsupervised triggers sat at
     ~0.5; below 0.65 a trigger fires too dirty to repair on).
  S3 SUPERVISED TYPING: P(edit class | wrong, observables) on dev errors — only if S2 passes.

Correctness label for train (no testsuite for train DBs): main-db denotation match vs gold.
Usage: .../python src/experiments/e024_error_mining/mine.py --train src/runs/e024_train_mining --dev src/runs/e019_par_repro
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))

from t2sql import executor
from mtsql.state import sql_state as S


# ---------- labels ----------

def deno(sql, db):
    if not sql:
        return None
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return None
    o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)


def main_db_correct(pred, gold, db):
    dg = deno(gold, db)
    if dg is None:                       # gold itself fails on main db -> unlabelable, skip
        return None
    return deno(pred, db) == dg


# ---------- repair-outcome space: pred→gold edit classes ----------

def edit_classes(pred, gold):
    sp, sg = S.extract(pred), S.extract(gold)
    if not (sp.parsed and sg.parsed):
        return {'E_unparsed'}
    cls = set()
    if set(sp.tables) != set(sg.tables):
        cls.add('E_join_tables')
    if (sorted(sp.sel_cols), sp.sel_star, sp.agg) != (sorted(sg.sel_cols), sg.sel_star, sg.agg):
        if sp.agg != sg.agg:
            cls.add('E_aggregate')
        else:
            cls.add('E_projection')
    p_cols = sorted(p[0] for p in sp.predicates)
    g_cols = sorted(p[0] for p in sg.predicates)
    p_vals = sorted(str(p[2]) for p in sp.predicates)
    g_vals = sorted(str(p[2]) for p in sg.predicates)
    if p_cols != g_cols:
        cls.add('E_predicate_col')
    elif p_vals != g_vals:
        cls.add('E_predicate_val')
    if sorted(sp.group_by) != sorted(sg.group_by):
        cls.add('E_group')
    if (sp.order_by, sp.limit) != (sg.order_by, sg.limit):
        cls.add('E_order_limit')
    if (sp.set_op or sg.set_op) and sp.set_op != sg.set_op:
        cls.add('E_set_op')
    return cls or {'E_equivalent_form'}   # denotation differs but states match = value/form subtleties


# ---------- observables (NO gold anywhere) ----------

Q_CUES = ['how many', 'count', 'which', 'what', 'list', 'show', 'all', 'average', 'most',
          'least', 'more than', 'less than', 'also', 'of these', 'of those', 'ones']

def features(t, prev_sql):
    q = t['question'].lower()
    st = t.get('sql_state') or {}
    ex = t.get('exec') or {}
    f = {}
    for c in Q_CUES:
        f[f'q:{c}'] = int(c in q)
    f['q_len'] = min(len(q.split()), 30) / 30
    f['turn_pos'] = min(t['turn_id'], 5) / 5
    f['first_turn'] = int(t['turn_id'] == 0)
    f['n_tables'] = min(len(st.get('tables', [])), 4) / 4
    f['sel_star'] = int(st.get('sel_star', False))
    f['has_agg'] = int(bool(st.get('agg')))
    f['n_preds'] = min(len(st.get('predicates', [])), 4) / 4
    f['has_group'] = int(bool(st.get('group_by')))
    f['has_order'] = int(st.get('order_by', False))
    f['exec_err'] = int(ex.get('status') != 'ok')
    f['exec_empty'] = int(ex.get('status') == 'ok' and ex.get('n_rows', 0) == 0)
    f['exec_rows'] = min(ex.get('n_rows', 0), 100) / 100
    f['exec_1row'] = int(ex.get('n_rows', 0) == 1)
    resp = t.get('response') or ''
    f['resp_len'] = min(len(resp), 8000) / 8000
    f['op_scratch'] = int('OPERATION: SCRATCH' in resp or 'OPERATION:SCRATCH' in resp)
    if prev_sql:
        a, b = set(t['pred_sql'].lower().split()), set(prev_sql.lower().split())
        f['sql_overlap_prev'] = len(a & b) / max(len(a | b), 1)
    else:
        f['sql_overlap_prev'] = 0.0
    return f


def load_run(path, dataset='sparc'):
    rows = []
    prev = {}
    for l in open(f'{path}/traces.jsonl', encoding='utf-8'):
        if not l.strip():
            continue
        t = json.loads(l)
        key = t['dialog_id']
        rows.append((t, prev.get(key)))
        prev[key] = t['pred_sql']
    return rows


# ---------- tiny logistic regression (numpy; no sklearn dependency) ----------

def train_logreg(X, y, epochs=300, lr=0.5, l2=1e-3):
    import numpy as np
    w = np.zeros(X.shape[1]); b = 0.0
    n = len(y)
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w)
        b -= lr * g.mean()
    return w, b


def auc(scores, labels):
    import numpy as np
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='src/runs/e024_train_mining')
    ap.add_argument('--dev', default='src/runs/e019_par_repro')
    ap.add_argument('--dataset', default='sparc')
    a = ap.parse_args()

    def db_path(db):
        return os.path.join('data', a.dataset, 'database', db, db + '.sqlite')

    sets = {}
    for name, path in (('train', a.train), ('dev', a.dev)):
        rows = load_run(path)
        lab, feats, cls_ctr, err_rows = [], [], Counter(), []
        for t, prev_sql in rows:
            ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
            if ok is None:
                continue
            lab.append(0 if ok else 1)
            feats.append(features(t, prev_sql))
            if not ok:
                cs = edit_classes(t['pred_sql'], t['gold'])
                for c in cs:
                    cls_ctr[c] += 1
                err_rows.append((t, cs))
        sets[name] = {'y': np.array(lab, dtype=float), 'feats': feats,
                      'cls': cls_ctr, 'err': err_rows}
        n = len(lab); ne = int(sum(lab))
        print(f'{name}: {n} labeled turns, wrong {ne} ({100*ne/max(n,1):.1f}%)  [main-db denotation]')

    # S1: repair-outcome distribution stability
    print('\n=== S1: edit-class distribution (repair-outcome space), train vs dev ===')
    keys = sorted(set(sets['train']['cls']) | set(sets['dev']['cls']))
    ttot = sum(sets['train']['cls'].values()) or 1
    dtot = sum(sets['dev']['cls'].values()) or 1
    l1 = 0.0
    for k in keys:
        pt = sets['train']['cls'][k] / ttot
        pd = sets['dev']['cls'][k] / dtot
        l1 += abs(pt - pd)
        print(f'  {k:18s} train {100*pt:5.1f}%   dev {100*pd:5.1f}%')
    print(f'  L1 distance = {l1:.3f}  (<=0.30 => distributions comparable => patterns transfer)')

    # S2: supervised trigger
    print('\n=== S2: supervised trigger P(wrong|observables), train->dev ===')
    fkeys = sorted(sets['train']['feats'][0])
    def mat(fs):
        return np.array([[f[k] for k in fkeys] for f in fs])
    Xtr, ytr = mat(sets['train']['feats']), sets['train']['y']
    Xdv, ydv = mat(sets['dev']['feats']), sets['dev']['y']
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    w, b = train_logreg((Xtr - mu) / sd, ytr)
    str_ = ((Xtr - mu) / sd) @ w + b
    sdv = ((Xdv - mu) / sd) @ w + b
    a_tr, a_dv = auc(str_, ytr == 1), auc(sdv, ydv == 1)
    print(f'  AUC train (fit) = {a_tr:.3f}   AUC DEV (transfer) = {a_dv:.3f}')
    print(f'  [unsupervised history: lexical lift~1 / potentials AUC~0.5 / self-check 16%]')
    # top-precision operating point: top-20% scored turns
    k = max(1, int(0.2 * len(sdv)))
    idx = np.argsort(-sdv)[:k]
    prec = ydv[idx].mean()
    print(f'  top-20% fired: precision {100*prec:.0f}% vs base {100*ydv.mean():.0f}% '
          f'(lift {prec/ydv.mean():.2f}), recall {ydv[idx].sum()/ydv.sum()*100:.0f}%')
    top_w = sorted(zip(fkeys, w), key=lambda x: -abs(x[1]))[:8]
    print('  top weights:', ', '.join(f'{k}={v:+.2f}' for k, v in top_w))
    gate = a_dv >= 0.65
    print(f'\n  GATE dev AUC >= 0.65: {"PASS -> S3 typing justified" if gate else "FAIL -> supervised trigger also cannot see the instances"}')

    if gate:
        print('\n=== S3: error typing P(class | wrong) on dev (majority + per-class transfer) ===')
        # one-vs-rest per top class
        for cname, _ in sets['train']['cls'].most_common(4):
            ytr_c = np.array([1.0 if cname in cs else 0.0 for _, cs in sets['train']['err']])
            Xtr_c = mat([features(t, None) for t, _ in sets['train']['err']])
            ydv_c = np.array([1.0 if cname in cs else 0.0 for _, cs in sets['dev']['err']])
            Xdv_c = mat([features(t, None) for t, _ in sets['dev']['err']])
            mu2, sd2 = Xtr_c.mean(0), Xtr_c.std(0) + 1e-9
            w2, b2 = train_logreg((Xtr_c - mu2) / sd2, ytr_c)
            s2 = ((Xdv_c - mu2) / sd2) @ w2 + b2
            print(f'  {cname:18s} dev AUC {auc(s2, ydv_c == 1):.3f}  '
                  f'(base {100*ydv_c.mean():.0f}%)')


if __name__ == '__main__':
    main()
