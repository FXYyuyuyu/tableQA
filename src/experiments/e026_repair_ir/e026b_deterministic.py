#!/usr/bin/env python3
"""e026b: deterministic operator chain — trigger -> typing -> PROJ_KEEP_PREV splice (zero API).

The one operator whose ARGUMENT is recoverable without gold: the previous turn's committed
projection (right whenever prev pred was right; mining says 21 dev projection errors are exactly
recoverable this way). Chain, pre-registered BEFORE scoring:
    trigger fires (same top-20% as e025)
    AND typing argmax == E_projection
    AND turn_id > 0 AND prev pred parses
    AND current projection != prev projection
    -> splice prev SELECT expressions into current SQL (sqlglot AST)
    ACCEPT iff the spliced SQL executes ok (projection repairs are execution-invisible in rows,
    so execution only guards against broken splices — the chain precision is the real acceptance).
GATE: net >= +3 turns (the R-family bar) -> join the deterministic stack.

Usage: PYTHONPATH=src:. .../python src/experiments/e026_repair_ir/e026b_deterministic.py
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e025_targeted_regen'))

import numpy as np
import sqlglot
from sqlglot import exp

from mine import features, load_run
from run import fit_models
from t2sql import executor
from t2sql.genutil import ex_correct

DEV_RUN = 'src/runs/e017_think_qwen'


def parse(sql):
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


def proj_key(ast):
    sel = ast.find(exp.Select) if ast is not None else None
    if sel is None:
        return None
    cols, star = [], False
    for e in sel.expressions:
        if list(e.find_all(exp.Star)):
            star = True
        cols.extend(c.name.lower() for c in e.find_all(exp.Column) if c.name)
    return (tuple(sorted(cols)), star)


def splice_projection(cur_sql, prev_sql):
    """Replace cur's SELECT expressions with prev's (as unqualified names / star, so sqlite can
    re-resolve against cur's FROM; ambiguity or missing columns -> execution error -> rejected)."""
    cur, prev = parse(cur_sql), parse(prev_sql)
    if cur is None or prev is None:
        return None
    psel = prev.find(exp.Select)
    csel = cur.find(exp.Select)
    if psel is None or csel is None:
        return None
    new_exprs = []
    for e in psel.expressions:
        if list(e.find_all(exp.Star)) and isinstance(e, exp.Star):
            new_exprs.append(exp.Star())
            continue
        e2 = e.copy()
        for c in e2.find_all(exp.Column):          # strip table qualifiers (aliases differ)
            c.set('table', None)
        if list(e2.find_all(exp.Star)):
            e2 = exp.Star()
        new_exprs.append(e2)
    csel.set('expressions', new_exprs)
    try:
        return cur.sql(dialect='sqlite')
    except Exception:
        return None


def main():
    print('fitting trigger+typing (train)...')
    fkeys, (mu, sd, w, b), typing = fit_models()
    dev_rows = load_run(DEV_RUN)
    X = np.array([[features(t, p)[k] for k in fkeys] for t, p in dev_rows])
    scores = ((X - mu) / sd) @ w + b
    k = int(0.2 * len(dev_rows))
    thresh = np.sort(scores)[-k]

    def predict_class(f):
        best, bp = None, -1e9
        x = np.array([f[kk] for kk in fkeys])
        for c, (mu2, sd2, w2, b2) in typing.items():
            pr = float(((x - mu2) / sd2) @ w2 + b2)
            if pr > bp:
                best, bp = c, pr
        return best

    by_dlg = defaultdict(dict)
    for t, _ in dev_rows:
        by_dlg[t['dialog_id']][t['turn_id']] = t

    fired = applied = fixed = broken = still = 0
    wins, losses = [], []
    for i, (t, p) in enumerate(dev_rows):
        if scores[i] < thresh or t['turn_id'] == 0:
            continue
        if predict_class(features(t, p)) != 'E_projection':
            continue
        fired += 1
        prev = by_dlg[t['dialog_id']].get(t['turn_id'] - 1)
        if not prev:
            continue
        pk_cur, pk_prev = proj_key(parse(t['pred_sql'])), proj_key(parse(prev['pred_sql']))
        if pk_cur is None or pk_prev is None or pk_cur == pk_prev:
            continue
        new_sql = splice_projection(t['pred_sql'], prev['pred_sql'])
        if not new_sql:
            continue
        ex = executor.run(new_sql, t['db_id'])
        if ex.status != 'ok':
            continue
        applied += 1
        before = ex_correct(t['pred_sql'], t['gold'], t['db_id'])
        after = ex_correct(new_sql, t['gold'], t['db_id'])
        if after and not before:
            fixed += 1
            if len(wins) < 3:
                wins.append((t['db_id'], t['question'][:50], t['pred_sql'][:80], new_sql[:80]))
        elif before and not after:
            broken += 1
            if len(losses) < 3:
                losses.append((t['db_id'], t['question'][:50], t['pred_sql'][:80], new_sql[:80]))
        elif not after:
            still += 1

    print(f'\nfired(typed proj, t>0): {fired}   applied (differs & splice execs): {applied}')
    print(f'FIXED {fixed} | BROKEN {broken} | still-wrong {still}   NET {fixed-broken:+d} '
          f'({100*(fixed-broken)/1203:+.2f}pp)')
    for tag, exs in (('WIN', wins), ('LOSS', losses)):
        for db, q, a, bb in exs:
            print(f'  [{tag}][{db}] {q}\n     was: {a}\n     now: {bb}')
    print(f'\nGATE net >= +3: {"PASS -> join stack" if fixed-broken >= 3 else "FAIL"}')


if __name__ == '__main__':
    main()
