#!/usr/bin/env python3
"""Zero-cost sizing: characterize the 7-candidate ORACLE-NEGATIVE turns (all 7 wrong) to bound a
query-plan candidate's ceiling. Structural-addressable = NO candidate matched gold's Role-State (all
got the SHAPE wrong -> a better structural generator could contribute it). Linking-only = SOME
candidate matched gold's structure but all wrong (columns/values) -> query-plan can't help.

Usage: PYTHONPATH=src:. python src/experiments/e043_cascade/sizing_queryplan.py
"""
import json
import os
import sys
from collections import defaultdict, Counter

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import sqlglot
from sqlglot import exp
from t2sql.genutil import ex_correct
from mtsql.state.rolestate import vector as rs_vector

CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def complexity(sql):
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return None
    tabs = len({t.name.lower() for t in a.find_all(exp.Table) if t.name})
    nest = len(list(a.find_all(exp.Select))) > 1
    grp = a.find(exp.Group) is not None
    setop = any(a.find(x) for x in (exp.Union, exp.Intersect, exp.Except))
    return {'tables': tabs, 'nest': nest, 'group': grp, 'setop': setop,
            'complex': tabs >= 2 or nest or setop}


def main():
    runs = {c: load(c) for c in CONFIGS}
    nl = {}
    for l in open('src/runs/e043_nlonly_clean/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); nl[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    keys = sorted(runs[CONFIGS[0]], key=lambda k: (int(k[0]), k[1]))

    n = oracle_pos = 0
    oneg = []
    for k in keys:
        t0 = runs[CONFIGS[0]][k]
        db, gold = t0['db_id'], t0['gold']
        n += 1
        cands = [runs[c][k]['pred_sql'] for c in CONFIGS if k in runs[c]]
        if k in nl:
            cands.append(nl[k])
        if any(ex_correct(s, gold, db) for s in cands):
            oracle_pos += 1
        else:
            oneg.append((k, db, gold, cands))

    print(f'turns={n}  oracle(any of 7 correct)={100*oracle_pos/n:.2f}%  '
          f'oracle-NEGATIVE(all 7 wrong)={len(oneg)} = {100*len(oneg)/n:.0f}%\n')

    struct = link = unparsed = 0
    cx_struct = Counter()
    for k, db, gold, cands in oneg:
        grs = rs_vector(gold)
        if grs is None:
            unparsed += 1
            continue
        # did ANY candidate match gold's Role-State (structure)?
        any_shape = any(rs_vector(s) == grs for s in cands)
        cx = complexity(gold)
        if any_shape:
            link += 1                    # shape available among candidates, all wrong = linking
        else:
            struct += 1                  # no candidate got gold's shape = structural (query-plan target)
            if cx:
                cx_struct['nest' if cx['nest'] else ('setop' if cx['setop'] else
                          ('multi-join' if cx['tables'] >= 2 else ('group' if cx['group'] else 'single')))] += 1

    tot = struct + link
    print('=== oracle-NEGATIVE split (query-plan ceiling) ===')
    print(f'  STRUCTURAL (no candidate got gold shape -> query-plan COULD add): {struct}/{tot} = '
          f'{100*struct/tot:.0f}%  = {100*struct/n:.1f}pp of QM-TS')
    print(f'  LINKING-only (shape available, all wrong cols/vals -> query-plan CANNOT help): {link}/{tot} = '
          f'{100*link/tot:.0f}%')
    print(f'\n=== the STRUCTURAL subset by gold complexity (query-plan sweet spot = nest/multi-join/setop) ===')
    for kind, c in cx_struct.most_common():
        print(f'  {kind:12s}: {c:3d} ({100*c/struct:.0f}% of structural)')
    sweet = cx_struct['nest'] + cx_struct['multi-join'] + cx_struct['setop']
    print(f'\n  query-plan SWEET SPOT (nest+multi-join+setop): {sweet}/{struct} of structural = '
          f'{100*sweet/n:.1f}pp OF QM-TS oracle ceiling (before selection/realization discount)')


if __name__ == '__main__':
    main()
