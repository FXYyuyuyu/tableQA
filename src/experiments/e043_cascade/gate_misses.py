#!/usr/bin/env python3
"""M2 gate-extension: mine the REAL misses (prior SQL wrong BUT current gate did NOT fire) and the
false-fires, to derive gate rules from actual error patterns (not imagined). Zero-cost.

Usage: PYTHONPATH=src:. python src/experiments/e043_cascade/gate_misses.py
"""
import json
import os
import re
import sys
from collections import defaultdict, Counter

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from t2sql import executor

SCALAR = re.compile(r'\b(how many|number of|count of|total number|the count|the average|the maximum|'
                    r'the minimum|the total|the sum|average of|maximum of|minimum of)\b', re.I)


def qtype(q):
    ql = ' ' + (q or '').lower() + ' '
    if SCALAR.search(ql):
        return 'aggregate'
    if re.search(r'\b(most|least|highest|lowest|maximum|minimum|top|largest|smallest|oldest|youngest|best)\b', ql):
        return 'superlative'
    if re.search(r'\b(not|without|never|no |except|other than|neither|none)\b', ql):
        return 'negation'
    if re.search(r'\b(each|every|per |for all|grouped)\b', ql):
        return 'per-group'
    if re.search(r'\b(also|as well|both|and also|in addition|besides)\b', ql):
        return 'set-add'
    return 'plain-list'


def gate_fires(prior_q, prior_sql, db):
    ex = executor.run(prior_sql or '', db)
    if ex.status != 'ok':
        return True
    if SCALAR.search(prior_q or ''):
        return not (ex.n_rows == 1 and len(ex.columns) == 1)
    return ex.n_rows == 0


def main():
    rows = [json.loads(l) for l in open('src/runs/e017_think_qwen/traces.jsonl') if l.strip()]
    by = defaultdict(dict)
    for t in rows:
        by[str(t['dialog_id'])][t['turn_id']] = t

    miss_by_type = Counter()          # prior-wrong AND gate missed, by prior question type
    fire_by_type = Counter()          # gate fired, by prior type (for precision-by-type)
    fire_wrong_by_type = Counter()
    examples = defaultdict(list)
    n_priorwrong = n_miss = 0
    for t in rows:
        d, ti = str(t['dialog_id']), t['turn_id']
        if ti == 0 or (ti - 1) not in by[d]:
            continue
        prev = by[d][ti - 1]
        pw = not ex_correct(prev['pred_sql'], prev['gold'], prev['db_id'])
        fired = gate_fires(prev['question'], prev['pred_sql'], t['db_id'])
        qt = qtype(prev['question'])
        if fired:
            fire_by_type[qt] += 1
            fire_wrong_by_type[qt] += pw
        if pw:
            n_priorwrong += 1
            if not fired:                              # MISS: prior wrong, gate silent
                n_miss += 1
                miss_by_type[qt] += 1
                pex = executor.run(prev['pred_sql'], prev['db_id'])
                gex = executor.run(prev['gold'], prev['db_id'])
                if len(examples[qt]) < 4:
                    examples[qt].append({
                        'prior_q': prev['question'][:70],
                        'prior_pred': prev['pred_sql'][:90], 'prior_gold': prev['gold'][:90],
                        'pred_shape': f'{pex.n_rows}r×{len(pex.columns)}c', 'gold_shape': f'{gex.n_rows}r×{len(gex.columns)}c'})

    print(f'prior-wrong turns={n_priorwrong} | gate MISSES (silent)={n_miss} = {100*n_miss/n_priorwrong:.0f}% of wrong priors\n')
    print('=== MISSES by prior question type (extension targets) ===')
    for qt, c in miss_by_type.most_common():
        print(f'  {qt:12s}: {c:3d}  ({100*c/n_miss:.0f}% of misses)')
    print('\n=== current gate precision BY prior type (where it already fires) ===')
    for qt in fire_by_type:
        print(f'  {qt:12s}: fired {fire_by_type[qt]:3d}, of which prior-wrong {fire_wrong_by_type[qt]:3d} '
              f'({100*fire_wrong_by_type[qt]/fire_by_type[qt]:.0f}%)')
    print('\n=== REAL miss examples (prior wrong, gate silent) — derive rules from these ===')
    for qt in ['superlative', 'negation', 'per-group', 'plain-list', 'set-add', 'aggregate']:
        if qt not in examples:
            continue
        print(f'\n--- {qt} ---')
        for e in examples[qt]:
            print(f"  Q: {e['prior_q']}")
            print(f"    pred[{e['pred_shape']}]: {e['prior_pred']}")
            print(f"    gold[{e['gold_shape']}]: {e['prior_gold']}")


if __name__ == '__main__':
    main()
