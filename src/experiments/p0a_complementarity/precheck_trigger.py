#!/usr/bin/env python3
"""P0-b PRE-CHECK (zero API): does the within-Qwen reasoning-mode disagreement have a harvestable
target, or is it G1 all over again?

The oracle over {e017 think, e014 no-think+retrieval} is 74.56% vs always-e017 65.09% (+9.5pp).
But G1 showed a 26pp disagreement-region headroom that NO gold-free mechanism could touch. Before
building any arbiter, check the shape of the target:

  1. TRIGGER: how often do the two configs disagree by DENOTATION (execution result)? A trigger is
     only useful if it fires on a minority of turns and concentrates the errors (lift >> 1).
  2. TARGET: on fired turns, always-e017 (source trust) vs pair-oracle. That margin — not the
     global +9.5pp — is what an arbiter must win. G1's equivalent margin was 51%->77%.
  3. WINNABILITY: how many fired turns are pair-unwinnable (both wrong)? Those cap the oracle and
     no选择 mechanism can fix them.

Usage: /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
    src/experiments/p0a_complementarity/precheck_trigger.py --a e017 --b e014
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from t2sql import executor

RES = 'src/experiments/p0a_complementarity/results_{a}_x_{b}.json'


def deno(sql, db):
    """Denotation = order-insensitive result set; None if the SQL errors."""
    if not sql:
        return None
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return None
    o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default='e017')
    ap.add_argument('--b', default='e014')
    args = ap.parse_args()
    rows = json.load(open(RES.format(a=args.a, b=args.b), encoding='utf-8'))['rows']

    fired = []
    for r in rows:
        da = deno(r['a_sql'], r['db_id'])
        db_ = deno(r['b_sql'], r['db_id'])
        r['fired'] = (da != db_)
        if r['fired']:
            fired.append(r)

    n = len(rows)
    nf = len(fired)
    a_all = sum(r['a_correct'] for r in rows) / n
    # trigger quality
    a_wrong_fired = sum(not r['a_correct'] for r in fired)
    a_wrong_all = sum(not r['a_correct'] for r in rows)
    prec = a_wrong_fired / nf if nf else 0
    base_rate = a_wrong_all / n
    lift = prec / base_rate if base_rate else 0
    recall = a_wrong_fired / a_wrong_all if a_wrong_all else 0

    print(f'=== 1. TRIGGER: denotation disagreement between {args.a} and {args.b} ===')
    print(f'  fires on {nf}/{n} turns ({100*nf/n:.0f}%)')
    print(f'  precision P(A wrong | fired) = {a_wrong_fired}/{nf} = {100*prec:.0f}%  '
          f'(base rate {100*base_rate:.0f}%, LIFT {lift:.2f})')
    print(f'  recall    P(fired | A wrong) = {a_wrong_fired}/{a_wrong_all} = {100*recall:.0f}%')

    if nf:
        a_f = sum(r['a_correct'] for r in fired) / nf
        b_f = sum(r['b_correct'] for r in fired) / nf
        orc_f = sum(r['a_correct'] or r['b_correct'] for r in fired) / nf
        both_wrong = sum(not r['a_correct'] and not r['b_correct'] for r in fired)
        print(f'\n=== 2. TARGET on the {nf} fired turns (what an arbiter must beat) ===')
        print(f'  always-{args.a} (source trust) : {100*a_f:.0f}%   <- THE BASELINE TO BEAT')
        print(f'  always-{args.b}                : {100*b_f:.0f}%')
        print(f'  pair-oracle                   : {100*orc_f:.0f}%')
        print(f'  arbiter headroom              : +{100*(orc_f-a_f):.0f}pp on fired turns')
        print(f'  pair-unwinnable (both wrong)  : {both_wrong}/{nf} ({100*both_wrong/nf:.0f}%) '
              f'-> no selector can fix these')

        # system-level: what perfect arbitration on fired turns buys end-to-end
        gain = (orc_f - a_f) * nf / n
        print(f'\n=== 3. SYSTEM-LEVEL ceiling ===')
        print(f'  always-{args.a} overall = {100*a_all:.2f}%')
        print(f'  + PERFECT arbitration on fired turns = {100*(a_all+gain):.2f}%  (+{100*gain:.2f}pp)')
        print(f'  reference: SOTA Rose-SQL@Qwen3-8B = 72.73%')
        print(f'  G1 precedent: fired-turn oracle 77% vs source-trust 51% (+26pp) -> harvested 0pp '
              f'by 3 arbiters. Our margin here is +{100*(orc_f-a_f):.0f}pp.')
    json.dump(rows, open(f'src/experiments/p0a_complementarity/fired_{args.a}_x_{args.b}.json',
                         'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
