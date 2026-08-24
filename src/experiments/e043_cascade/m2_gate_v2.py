#!/usr/bin/env python3
"""M2 gate v2: add the data-grounded CROSS-TURN CONTAINMENT rule to the shape rule, measure marginal
gain. Refinement turn -> current result should be a SUBSET of prior result; set-add -> SUPERSET.
Violation (with matching column count) = trust-branch suspect -> re-derive. Zero-cost (offline).

Usage: PYTHONPATH=src:. python src/experiments/e043_cascade/m2_gate_v2.py
"""
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()
from mtsql.data.loader import load_dialogues

SCALAR = re.compile(r'\b(how many|number of|count of|total number|the count|the average|the maximum|'
                    r'the minimum|the total|the sum|average of|maximum of|minimum of)\b', re.I)
REFINE = re.compile(r'\b(of these|of those|of them|these|those|only those|which (of|ones)|just those)\b', re.I)
SETADD = re.compile(r'\b(also|as well|both|in addition|besides|include)\b', re.I)


def align_nlonly():
    dialogs = load_dialogues('sparc', 'dev')
    out = {}
    for shard in (0, 1):
        f = f'src/runs/_nlonly_{shard}.jsonl'
        if not os.path.exists(f):
            continue
        preds = [json.loads(l) for l in open(f)]
        idx = 0
        for i, dlg in enumerate(dialogs):
            if i % 2 != shard:
                continue
            for j in range(len(dlg['interaction'])):
                if idx < len(preds):
                    out[(str(i), j)] = preds[idx]['pred_sql']; idx += 1
    return out


def shape_gate(prior_q, prior_sql, db):
    ex = executor.run(prior_sql or '', db)
    if ex.status != 'ok':
        return True
    if SCALAR.search(prior_q or ''):
        return not (ex.n_rows == 1 and len(ex.columns) == 1)
    return ex.n_rows == 0


def containment_gate(cur_q, cur_sql, prior_sql, db):
    """refinement: cur rows should be SUBSET of prior; set-add: SUPERSET. Only when col-count matches."""
    ref = bool(REFINE.search(cur_q or ''))
    add = bool(SETADD.search(cur_q or ''))
    if not (ref or add):
        return False
    a = executor.run(cur_sql or '', db)
    b = executor.run(prior_sql or '', db)
    if a.status != 'ok' or b.status != 'ok' or len(a.columns) != len(b.columns):
        return False                                  # not comparable
    sa, sb = set(a.rows), set(b.rows)
    if ref:
        return not sa.issubset(sb)                    # refinement result not ⊆ prior -> suspect
    return not sb.issubset(sa)                         # set-add: prior not ⊆ current -> suspect


def main():
    nl = align_nlonly()
    rows = [json.loads(l) for l in open('src/runs/e017_think_qwen/traces.jsonl') if l.strip()]
    by = defaultdict(dict)
    for t in rows:
        by[str(t['dialog_id'])][t['turn_id']] = t

    stat = defaultdict(int)
    pol = defaultdict(int)                             # policy correct counts
    for t in rows:
        d, ti = str(t['dialog_id']), t['turn_id']
        ph_ok = bool(ex_correct(t['pred_sql'], t['gold'], t['db_id']))
        nl_pred = nl.get((d, ti))
        nl_ok = bool(ex_correct(nl_pred, t['gold'], t['db_id'])) if nl_pred is not None else ph_ok
        g_shape = g_cont = False
        if ti > 0 and (ti - 1) in by[d]:
            prev = by[d][ti - 1]
            g_shape = shape_gate(prev['question'], prev['pred_sql'], t['db_id'])
            g_cont = containment_gate(t['question'], t['pred_sql'], prev['pred_sql'], t['db_id'])
        rederive = (nl_ok if nl_pred is not None else ph_ok)
        pol['pred_h'] += ph_ok
        pol['shape'] += (rederive if g_shape else ph_ok)
        pol['cont'] += (rederive if g_cont else ph_ok)
        pol['both'] += (rederive if (g_shape or g_cont) else ph_ok)
        # containment standalone diagnostics
        if g_cont:
            stat['cont_fire'] += 1
            if ti > 0 and not ex_correct(by[d][ti - 1]['pred_sql'], by[d][ti - 1]['gold'], t['db_id']):
                stat['cont_fire_priorwrong'] += 1
            stat['cont_fire_trust_ok'] += ph_ok
            stat['cont_fire_rederive_ok'] += rederive
        if g_cont and not g_shape:
            stat['cont_only'] += 1                    # NEW turns the containment rule adds

    n = len(rows)
    print(f'turns={n}')
    print(f'\n=== containment rule standalone ===')
    cf = stat['cont_fire']
    print(f'  fires: {cf}  (adds {stat["cont_only"]} NEW turns beyond shape gate)')
    if cf:
        print(f'  precision (prior wrong | fire): {stat["cont_fire_priorwrong"]}/{cf} = {100*stat["cont_fire_priorwrong"]/cf:.0f}%')
        print(f'  on cont-fired: trust {100*stat["cont_fire_trust_ok"]/cf:.0f}% vs re-derive {100*stat["cont_fire_rederive_ok"]/cf:.0f}%')
    print(f'\n=== policy QM-TS (full dev) ===')
    for k, lbl in [('pred_h', 'pred-H (always trust)'), ('shape', 'M2 shape-gate only'),
                   ('cont', 'M2 containment-gate only'), ('both', 'M2 shape OR containment')]:
        print(f'  {lbl:28s}: {100*pol[k]/n:.2f}   (Δ vs pred-H {100*(pol[k]-pol["pred_h"])/n:+.2f})')


if __name__ == '__main__':
    main()
