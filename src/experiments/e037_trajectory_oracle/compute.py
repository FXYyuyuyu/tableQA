#!/usr/bin/env python3
"""e037 (zero API): answers user's Q3 (why greedy TOP5 excludes e017) and Q4 (correct SQL != usable
reasoning trajectory) — the two that decide whether the "TOP5 rejection-sampling for SFT" plan holds.

Q3: greedy picks by MARGINAL coverage, not solo accuracy. e030b (=e017 + deterministic R1/R2 repair)
    dominates e017, so e017's marginal is ~0. And the broken e008b enters TOP5 via LUCKY corrects
    (turns where its garbage happens to hit the right denotation). We recompute a CLEAN greedy
    excluding proven-broken branches, and measure exactly how much e008b inflates Oracle@5.

Q4: for STaR-style rejection-sampling SFT we need turns where the MODEL'S OWN GENERATION reasoned to
    the correct SQL — NOT turns rescued by deterministic post-processing (value_snap, R1/R2 AST
    repair, e008b's assembler). We re-derive the RAW SQL from each trace's `response` (structured
    parse, NO snap/repair/assembler) and recompute a TRAJECTORY-USABLE oracle. The gap between
    final-SQL oracle and trajectory-usable oracle is the amount of "82% coverage" that is post-hoc
    fixes, not usable training trajectories.

Usage: PYTHONPATH=src:. python src/experiments/e037_trajectory_oracle/compute.py
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from mtsql.gen.parser import structured_postprocess, coe_postprocess

RUNS = ['e005_full_qwen', 'e007_mult_qwen', 'e008a_state_hist', 'e008b_binding',
        'e008c_transition_qwen', 'e010_slotvalue_qwen', 'e012_rolestate_qwen',
        'e013_iso_retrieval_qwen', 'e014_iso_reason_qwen', 'e015_embed_retrieval_qwen',
        'e016_ctxembed_qwen', 'e017_think_qwen', 'e018_plain_think_qwen', 'e019_par_repro',
        'e020_think_iso_retrieval', 'e028_frame_qwen', 'e029_mschema_qwen',
        'e030_online_repair', 'e030b_history_repair']
BROKEN = {'e008b_binding', 'e012_rolestate_qwen'}
# deterministic post-processing that is NOT part of the model's reasoning trajectory
POSTPROC = {'e008b_binding': 'assembler', 'e030_online_repair': 'R1R2', 'e030b_history_repair': 'R1R2'}


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l)
        d[(t['dialog_id'], t['turn_id'])] = t
    return d


def raw_sql_from_response(t):
    """The SQL the model ITSELF produced, before deterministic snap/repair/assembler. This is what a
    rejection-sampling SFT trajectory would actually contain."""
    resp = t.get('response') or ''
    # all these branches are structured/plain/frame -> structured_postprocess reads the plan's SQL
    # (value_snap and R1/R2 act AFTER this on pred_sql; assembler replaces pred_sql entirely)
    try:
        return structured_postprocess(resp, '')
    except Exception:
        return ''


def main():
    data = {r: load(r) for r in RUNS}
    keys = sorted(set.intersection(*[set(d) for d in data.values()]),
                  key=lambda k: (int(k[0]), k[1]))
    n = len(keys)
    print(f'{len(RUNS)} branches, {n} aligned turns\n')

    final_ok = defaultdict(dict)   # correctness of pred_sql (final, post-processed)
    traj_ok = defaultdict(dict)    # correctness of the model's RAW generated SQL
    for r in RUNS:
        for k in keys:
            t = data[r][k]
            gold, db = t['gold'], t['db_id']
            final_ok[k][r] = bool(ex_correct(t['pred_sql'], gold, db))
            raw = raw_sql_from_response(t)
            traj_ok[k][r] = bool(ex_correct(raw, gold, db)) if raw else False

    def oracle(subset, table):
        return sum(any(table[k][r] for r in subset) for k in keys) / n

    # ---- Q3: clean greedy (exclude broken) + e008b inflation ----
    def greedy(pool, table):
        remaining = set(keys); chosen = []; curve = []
        while remaining and len(chosen) < len(pool):
            best_r = max((r for r in pool if r not in chosen),
                         key=lambda r: sum(table[k][r] for k in remaining))
            newly = {k for k in remaining if table[k][best_r]}
            remaining -= newly; chosen.append(best_r)
            curve.append((best_r, len(newly), 1 - len(remaining) / n))
        return curve

    print('=== Q3: greedy by MARGINAL coverage — FINAL-SQL, ALL branches ===')
    for r, add, cum in greedy(RUNS, final_ok)[:6]:
        print(f'  +{r:26s} adds {add:4d}  cum {100*cum:.2f}%')
    print(f'  e017 solo={100*sum(final_ok[k]["e017_think_qwen"] for k in keys)/n:.2f}  '
          f'e030b solo={100*sum(final_ok[k]["e030b_history_repair"] for k in keys)/n:.2f}  '
          f'(e030b = e017+R1R2, dominates e017 -> e017 marginal ~0)')

    print('\n=== Q3: CLEAN greedy — FINAL-SQL, exclude broken (e008b,e012) ===')
    clean = [r for r in RUNS if r not in BROKEN]
    cg = greedy(clean, final_ok)
    for r, add, cum in cg[:6]:
        print(f'  +{r:26s} adds {add:4d}  cum {100*cum:.2f}%')
    o5_all = oracle([r for r, _, _ in greedy(RUNS, final_ok)[:5]], final_ok)
    o5_clean = oracle([r for r, _, _ in cg[:5]], final_ok)
    print(f'  Oracle@5 all={100*o5_all:.2f}  clean={100*o5_clean:.2f}  '
          f'e008b inflation={100*(o5_all-o5_clean):+.2f}pp')

    # ---- Q4: trajectory-usable oracle ----
    print('\n=== Q4: correct SQL vs usable TRAJECTORY (model raw gen, no snap/repair/assembler) ===')
    print(f'{"branch":26s} {"final":>7s} {"traj":>7s} {"gap":>6s}')
    for r in RUNS:
        f = sum(final_ok[k][r] for k in keys) / n
        tr = sum(traj_ok[k][r] for k in keys) / n
        tag = f'  <- {POSTPROC[r]}' if r in POSTPROC else ''
        print(f'{r:26s} {100*f:6.2f}% {100*tr:6.2f}% {100*(f-tr):+5.2f}{tag}')

    clean5 = [r for r, _, _ in cg[:5]]
    print(f'\nclean TOP5 = {clean5}')
    print(f'  FINAL-SQL     Oracle@5 = {100*oracle(clean5, final_ok):.2f}%')
    print(f'  TRAJECTORY    Oracle@5 = {100*oracle(clean5, traj_ok):.2f}%   '
          f'<- usable for rejection-sampling SFT')
    print(f'  FINAL  Oracle@all(clean) = {100*oracle(clean, final_ok):.2f}%')
    print(f'  TRAJ   Oracle@all(clean) = {100*oracle(clean, traj_ok):.2f}%')
    solo_best = max(sum(traj_ok[k][r] for k in keys) / n for r in clean)
    print(f'  best single-branch trajectory coverage = {100*solo_best:.2f}%')
    print(f'  => trajectory headroom of pool over best single = '
          f'+{100*(oracle(clean, traj_ok)-solo_best):.2f}pp')


if __name__ == '__main__':
    main()
