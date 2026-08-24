#!/usr/bin/env python3
"""M2 zero-cost sizing: execution-plausibility distrust gate -> selective re-derivation.
Gate fires (prior SUSPECT) when prior SQL's result SHAPE mismatches prior QUESTION TYPE.
On gate-fired turns, M2 uses the NL-only (re-derive) prediction instead of pred-H (trust prior).
Both prediction sets already exist -> the whole M2 policy is scored OFFLINE, no generation.

Usage: PYTHONPATH=src:. python src/experiments/e043_cascade/m2_sizing.py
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


def align_nlonly():
    """map each NL-only prediction back to (dialog_id, turn_id) by replaying the shard iteration."""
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
                    out[(str(i), j)] = preds[idx]['pred_sql']
                    idx += 1
    return out


def shape_mismatch(prior_q, prior_sql, db):
    """gate: does prior SQL's result shape contradict the prior question type?"""
    ex = executor.run(prior_sql or '', db)
    if ex.status != 'ok':
        return True                                   # error = suspect
    scalar = bool(SCALAR.search(prior_q or ''))
    if scalar:
        return not (ex.n_rows == 1 and len(ex.columns) == 1)   # scalar q must be 1x1
    if ex.n_rows == 0:
        return True                                   # non-scalar but empty = suspect
    return False


def main():
    nl = align_nlonly()
    rows = [json.loads(l) for l in open('src/runs/e017_think_qwen/traces.jsonl') if l.strip()]
    by = defaultdict(dict)
    for t in rows:
        by[str(t['dialog_id'])][t['turn_id']] = t

    n = fire = fire_priorwrong = 0
    ph = nlo = m2 = 0                                  # policy TS counters
    fire_trust_ok = fire_rederive_ok = 0
    for t in rows:
        d, ti = str(t['dialog_id']), t['turn_id']
        n += 1
        ph_ok = bool(ex_correct(t['pred_sql'], t['gold'], t['db_id']))
        ph += ph_ok
        nl_pred = nl.get((d, ti))
        nl_ok = bool(ex_correct(nl_pred, t['gold'], t['db_id'])) if nl_pred is not None else ph_ok
        nlo += nl_ok
        # gate: needs a prior turn
        gate = False
        if ti > 0 and (ti - 1) in by[d]:
            prev = by[d][ti - 1]
            gate = shape_mismatch(prev['question'], prev['pred_sql'], t['db_id'])
        if gate:
            fire += 1
            prev = by[d][ti - 1]
            if not ex_correct(prev['pred_sql'], prev['gold'], prev['db_id']):
                fire_priorwrong += 1
            fire_trust_ok += ph_ok
            fire_rederive_ok += nl_ok
            m2 += nl_ok if nl_pred is not None else ph_ok   # M2: on fire -> re-derive (NL-only)
        else:
            m2 += ph_ok                                     # else -> trust prior (pred-H)

    print(f'turns={n}  NL-only aligned={len(nl)}')
    print(f'\n=== gate (prior result shape mismatches prior question type) ===')
    print(f'  fire rate: {fire}/{n} = {100*fire/n:.0f}%')
    print(f'  gate precision (prior actually WRONG | fire): {fire_priorwrong}/{fire} = {100*fire_priorwrong/fire:.0f}%')
    print(f'\n=== on gate-fired turns: trust(pred-H) vs re-derive(NL-only) ===')
    print(f'  trust    correct: {fire_trust_ok}/{fire} = {100*fire_trust_ok/fire:.1f}%')
    print(f'  re-derive correct: {fire_rederive_ok}/{fire} = {100*fire_rederive_ok/fire:.1f}%')
    print(f'  -> re-derive − trust on fired turns: {100*(fire_rederive_ok-fire_trust_ok)/fire:+.1f}pp')
    print(f'\n=== policy QM-TS (full dev) ===')
    print(f'  pred-H (always trust)  : {100*ph/n:.2f}')
    print(f'  NL-only (always rederive): {100*nlo/n:.2f}')
    print(f'  M2 (gate: fire->rederive, else trust): {100*m2/n:.2f}  (Δ vs pred-H {100*(m2-ph)/n:+.2f})')


if __name__ == '__main__':
    main()
