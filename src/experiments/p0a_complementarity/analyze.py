#!/usr/bin/env python3
"""P0-a: model-complementarity matrix + combined oracle ON THE THINK BASE (zero API).

The 50%-model-specific finding predates think. think was the biggest lever we have (+3.58pp) and it
specifically attacks interpretation errors — the very class we suspected was SHARED (both models
failing the same hard items). So think could have eaten either the shared half or the specific half,
and the whole complementarity thesis rests on which. Measure it before spending anything on
selection.

Compares, per turn, official test-suite EX correctness of:
  A = e017_think_qwen  (Qwen3-8B + think + structured + demos + snap)   <- our best
  B = e006f_full_ds    (deepseek-v4-pro, same structured stack)         <- the strong model

GATE (pre-registered, docs/STATUS_AND_PLAN.md): combined oracle >= 0.72 AND model-specific
share >= 40% -> attacking selection is justified; else complementarity is dead, drop P0-b.

CAVEAT this script must not paper over: the two runs have DIFFERENT predicted histories, so a
turn's context differs between A and B. The oracle below is therefore a per-turn union bound, NOT
an achievable online system (an online router would change the history it commits). It is an UPPER
bound on what any selector could reach — which is exactly what a go/no-go gate needs.

Usage: /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/p0a_complementarity/analyze.py
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
from t2sql.genutil import ex_correct

RUNS = {                                  # all Qwen3-8B unless noted
    'e017': 'src/runs/e017_think_qwen/traces.jsonl',      # think + structured + demos + snap (best)
    'e018': 'src/runs/e018_plain_think_qwen/traces.jsonl', # think + plain (no structured plan)
    'e005': 'src/runs/e005_full_qwen/traces.jsonl',        # structured, NO think
    'e014': 'src/runs/e014_iso_reason_qwen/traces.jsonl',  # rose-sql retrieval variant, no think
    'e006f': 'src/runs/e006f_full_ds/traces.jsonl',        # deepseek-v4-pro (DIFFERENT base!)
    'e023': 'src/runs/e023_ds7b_dev/traces.jsonl',         # deepseek-coder-7b LOCAL (same weight class)
}
OUT_DIR = 'src/experiments/p0a_complementarity'


def load(path):
    by_key = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            by_key[(str(t['dialog_id']), t['turn_id'])] = t
    return by_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default='e017')
    ap.add_argument('--b', default='e006f')
    args = ap.parse_args()
    A_RUN, B_RUN = RUNS[args.a], RUNS[args.b]
    OUT = os.path.join(OUT_DIR, f'results_{args.a}_x_{args.b}.json')
    print(f'=== A={args.a} ({A_RUN})\n=== B={args.b} ({B_RUN})')
    A, B = load(A_RUN), load(B_RUN)
    keys = sorted(set(A) & set(B), key=lambda k: (int(k[0]), k[1]))
    print(f'aligned turns: {len(keys)}  (A={len(A)} B={len(B)})')

    rows = []
    for k in keys:
        a, b = A[k], B[k]
        assert a['gold'] == b['gold'], f'gold mismatch at {k}'
        ca = ex_correct(a['pred_sql'], a['gold'], a['db_id'])
        cb = ex_correct(b['pred_sql'], b['gold'], b['db_id'])
        rows.append({'dialog_id': k[0], 'turn_id': k[1], 'db_id': a['db_id'],
                     'question': a['question'], 'gold': a['gold'],
                     'a_sql': a['pred_sql'], 'b_sql': b['pred_sql'],
                     'a_correct': bool(ca), 'b_correct': bool(cb),
                     'turn_pos': k[1], 'n_turns': a.get('n_turns')})

    n = len(rows)
    both = sum(r['a_correct'] and r['b_correct'] for r in rows)
    only_a = sum(r['a_correct'] and not r['b_correct'] for r in rows)
    only_b = sum(r['b_correct'] and not r['a_correct'] for r in rows)
    neither = sum(not r['a_correct'] and not r['b_correct'] for r in rows)
    oracle = (both + only_a + only_b) / n

    print('\n=== 1. complementarity matrix (per-turn test-suite EX) ===')
    print(f'  both correct      : {both:4d}  ({100*both/n:.1f}%)')
    print(f'  only A            : {only_a:4d}  ({100*only_a/n:.1f}%)')
    print(f'  only B            : {only_b:4d}  ({100*only_b/n:.1f}%)')
    print(f'  neither           : {neither:4d}  ({100*neither/n:.1f}%)')
    print(f'  A alone = {100*(both+only_a)/n:.2f}%   B alone = {100*(both+only_b)/n:.2f}%')
    print(f'  COMBINED ORACLE   = {100*oracle:.2f}%   (gate: >= 72.0%)')

    err_union = only_a + only_b + neither
    specific = only_a + only_b
    share = specific / err_union if err_union else 0
    print('\n=== 2. error decomposition (union of the two models errors) ===')
    print(f'  error union: {err_union}  = shared(neither) {neither} ({100*neither/err_union:.0f}%) '
          f'+ model-specific {specific} ({100*share:.0f}%)')
    print(f'  (gate: model-specific >= 40%)')

    print('\n=== 3. by turn position (does think shift complementarity into later turns?) ===')
    pos = Counter()
    for r in rows:
        p = min(r['turn_pos'], 3)
        pos[(p, 'n')] += 1
        pos[(p, 'a')] += r['a_correct']
        pos[(p, 'b')] += r['b_correct']
        pos[(p, 'o')] += (r['a_correct'] or r['b_correct'])
    for p in sorted({k[0] for k in pos}):
        nn = pos[(p, 'n')]
        lbl = f'turn {p}' if p < 3 else 'turn 3+'
        print(f'  {lbl:8s} n={nn:4d}  A={100*pos[(p,"a")]/nn:5.1f}%  B={100*pos[(p,"b")]/nn:5.1f}%  '
              f'oracle={100*pos[(p,"o")]/nn:5.1f}%')

    gate_oracle = oracle >= 0.72
    gate_share = share >= 0.40
    print(f'\n=== PRE-REGISTERED GATE ===')
    print(f'  oracle {100*oracle:.2f}% >= 72%      : {"PASS" if gate_oracle else "FAIL"}')
    print(f'  model-specific {100*share:.0f}% >= 40% : {"PASS" if gate_share else "FAIL"}')
    print(f'  -> {"P0-b (cross-series arbiter) JUSTIFIED" if gate_oracle and gate_share else "complementarity DEAD; do not spend on selection"}')

    json.dump({'n': n, 'both': both, 'only_a': only_a, 'only_b': only_b, 'neither': neither,
               'oracle': oracle, 'a_alone': (both + only_a) / n, 'b_alone': (both + only_b) / n,
               'specific_share': share, 'gate_oracle': gate_oracle, 'gate_share': gate_share,
               'rows': rows}, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'saved -> {OUT}')


if __name__ == '__main__':
    main()
