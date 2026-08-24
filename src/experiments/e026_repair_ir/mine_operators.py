#!/usr/bin/env python3
"""e026a: does a COMPACT REPAIR-OPERATOR IR exist? (zero API — the load-bearing premise of the
user's repair-demonstration proposal, measured before building anything.)

The proposal: represent pred→gold repairs as abstract operators (schema-agnostic), let the model
learn the repair PROCESS via retrieved demonstrations at trigger time. This only works if:
  P1 the repair space is COMPACT: top-3 operators cover most of each error class;
  P2 the class→operator mapping TRANSFERS: operator histograms similar train vs dev (L1);
  P3 (for the deterministic variant) the operator's ARGUMENT is recoverable at inference without
     gold — e.g. OP_PROJ_KEEP_PREV needs the previous turn's projection, which is available and
     RIGHT whenever the previous pred was correct.

Operator vocabulary (clause-level, from SQLState diffs):
  projection: PROJ_TO_STAR | PROJ_TO_NAMED | PROJ_EDIT_COLS  (+ flag KEEP_PREV when gold proj ==
              prev-turn gold proj — the multi-turn inheritance signature)
  aggregate:  AGG_SWAP(a->b) incl. add/drop
  tables:     TABLES_DROP | TABLES_ADD | TABLES_SWAP
  where:      WHERE_COL_SWAP (same values, wrong column) | WHERE_VAL | WHERE_ADD | WHERE_DROP | WHERE_REWRITE
  group:      GROUP_ADD | GROUP_DROP | GROUP_SWAP
  order:      ORDER_LIMIT_FIX
  setop:      SETOP_FIX

Usage: PYTHONPATH=src:. .../python src/experiments/e026_repair_ir/mine_operators.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))

from mine import load_run, main_db_correct
from mtsql.state import sql_state as S

TRAIN_RUN = 'src/runs/e024_train_mining'
DEV_RUN = 'src/runs/e017_think_qwen'


def operators(pred, gold, prev_gold_sql=None, prev_pred_sql=None):
    """Primary repair operators pred->gold (may be several; each is one clause family)."""
    sp, sg = S.extract(pred), S.extract(gold)
    if not sp.parsed or not sg.parsed:
        return ['UNPARSED'], {}
    ops, flags = [], {}
    # projection
    proj_differs = (sorted(sp.sel_cols), sp.sel_star) != (sorted(sg.sel_cols), sg.sel_star)
    if proj_differs:
        if sg.sel_star and not sp.sel_star:
            ops.append('PROJ_TO_STAR')
        elif sp.sel_star and not sg.sel_star:
            ops.append('PROJ_TO_NAMED')
        else:
            ops.append('PROJ_EDIT_COLS')
        if prev_gold_sql:
            pg = S.extract(prev_gold_sql)
            if pg.parsed and (sorted(pg.sel_cols), pg.sel_star) == (sorted(sg.sel_cols), sg.sel_star):
                flags['KEEP_PREV'] = True                 # gold proj == prev gold proj
                if prev_pred_sql:
                    pp = S.extract(prev_pred_sql)
                    flags['PREV_PRED_HAS_IT'] = (pp.parsed and
                        (sorted(pp.sel_cols), pp.sel_star) == (sorted(sg.sel_cols), sg.sel_star))
    if sp.agg != sg.agg:
        ops.append(f'AGG_SWAP({sp.agg or "-"}->{sg.agg or "-"})')
    tp, tg = set(sp.tables), set(sg.tables)
    if tp != tg:
        ops.append('TABLES_DROP' if tp > tg else ('TABLES_ADD' if tp < tg else 'TABLES_SWAP'))
    # where
    cp = sorted(p[0] for p in sp.predicates); cg = sorted(p[0] for p in sg.predicates)
    vp = sorted(str(p[2]) for p in sp.predicates); vg = sorted(str(p[2]) for p in sg.predicates)
    if (cp, vp) != (cg, vg):
        if len(sp.predicates) < len(sg.predicates):
            ops.append('WHERE_ADD')
        elif len(sp.predicates) > len(sg.predicates):
            ops.append('WHERE_DROP')
        elif cp != cg and vp == vg:
            ops.append('WHERE_COL_SWAP')
        elif cp == cg and vp != vg:
            ops.append('WHERE_VAL')
        else:
            ops.append('WHERE_REWRITE')
    if sorted(sp.group_by) != sorted(sg.group_by):
        ops.append('GROUP_ADD' if not sp.group_by else ('GROUP_DROP' if not sg.group_by else 'GROUP_SWAP'))
    if (sp.order_by, sp.limit) != (sg.order_by, sg.limit):
        ops.append('ORDER_LIMIT_FIX')
    if sp.set_op != sg.set_op:
        ops.append('SETOP_FIX')
    if not ops:
        ops.append('EQUIV_FORM')                          # denotation差 but clause-equal (aliasing etc.)
    return ops, flags


def collect(run):
    """Yield (turn, ops, flags, n_ops) for every WRONG turn, with prev-gold/prev-pred context."""
    rows = load_run(run)
    by_dlg = defaultdict(dict)
    for t, _ in rows:
        by_dlg[t['dialog_id']][t['turn_id']] = t
    out = []
    for t, _ in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None or ok:
            continue
        prev = by_dlg[t['dialog_id']].get(t['turn_id'] - 1)
        ops, flags = operators(t['pred_sql'], t['gold'],
                               prev['gold'] if prev else None,
                               prev['pred_sql'] if prev else None)
        out.append((t, ops, flags))
    return out


def report(name, errs):
    ops_all = Counter()
    n_single = 0
    for _, ops, _ in errs:
        for o in ops:
            ops_all[o] += 1
        n_single += (len(ops) == 1)
    n = len(errs)
    print(f'\n===== {name}: {n} errors =====')
    print(f'  single-operator errors (one clause family wrong): {n_single} ({100*n_single/n:.0f}%)')
    # collapse AGG_SWAP args for coverage stats
    coll = Counter()
    for o, c in ops_all.items():
        coll[o.split('(')[0]] += c
    total = sum(coll.values())
    print(f'  operator histogram (clause families; an error can have several):')
    for o, c in coll.most_common():
        print(f'    {o:16s} {c:4d}  ({100*c/total:.0f}% of ops, {100*c/n:.0f}% of errors)')
    top3 = sum(c for _, c in coll.most_common(3))
    print(f'  top-3 family coverage: {100*top3/total:.0f}% of ops')
    # the multi-turn inheritance signature
    proj_errs = [(t, o, f) for t, o, f in errs if any(x.startswith('PROJ') for x in o)]
    kp = [f for _, _, f in proj_errs if f.get('KEEP_PREV')]
    kp_avail = [f for f in kp if f.get('PREV_PRED_HAS_IT')]
    if proj_errs:
        print(f'  projection errors: {len(proj_errs)}; gold proj == PREV gold proj (KEEP_PREV): '
              f'{len(kp)} ({100*len(kp)/len(proj_errs):.0f}%)')
        print(f'    ...and prev PRED already had that projection (deterministically recoverable): '
              f'{len(kp_avail)} ({100*len(kp_avail)/max(len(kp),1):.0f}% of KEEP_PREV)')
    return coll, n


def main():
    tr = collect(TRAIN_RUN)
    dv = collect(DEV_RUN)
    ctr, ntr = report('TRAIN (e024)', tr)
    cdv, ndv = report('DEV (e017)', dv)
    keys = set(ctr) | set(cdv)
    ttr, tdv = sum(ctr.values()), sum(cdv.values())
    l1 = sum(abs(ctr.get(k, 0) / ttr - cdv.get(k, 0) / tdv) for k in keys)
    print(f'\noperator-space distribution transfer train->dev: L1 = {l1:.3f} '
          f'(edit-class space was 0.112)')
    print('\nGATES: P1 compact = single-op >= 50% and top-3 >= 50%;  P2 transfer = L1 <= 0.30')


if __name__ == '__main__':
    main()
