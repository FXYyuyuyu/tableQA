#!/usr/bin/env python3
"""e035: FULL N-WAY UNION ORACLE across every full-dev Qwen3-8B training-free branch we've
generated (zero API, zero new compute — every trace already exists on disk).

Answers the user's decisive question: merge every system's prediction per question; a question
counts correct if ANY branch got it right. This is the TRUE upper bound on what selection/routing
across our existing branches could ever buy us — distinct from every PAIRWISE oracle computed so
far (P0-a did only 2-way comparisons). If this N-way oracle is high (75-80), the ensemble/routing
family (killed pairwise, e.g. G1, e031) deserves a serious second look with N>2 branches. If it's
still ~67-68, diversity really is exhausted and every prior pairwise reading generalizes.

Usage: PYTHONPATH=src:. python src/experiments/e035_union_oracle/compute.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.getcwd())
from t2sql.genutil import ex_correct

RUNS = [
    'e005_full_qwen', 'e007_mult_qwen', 'e008a_state_hist', 'e008b_binding',
    'e008c_transition_qwen', 'e010_slotvalue_qwen', 'e012_rolestate_qwen',
    'e013_iso_retrieval_qwen', 'e014_iso_reason_qwen', 'e015_embed_retrieval_qwen',
    'e016_ctxembed_qwen', 'e017_think_qwen', 'e018_plain_think_qwen', 'e019_par_repro',
    'e020_think_iso_retrieval', 'e028_frame_qwen', 'e029_mschema_qwen',
    'e030_online_repair', 'e030b_history_repair',
]


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l)
        d[(t['dialog_id'], t['turn_id'])] = t
    return d


CLEAN = [r for r in RUNS if r not in ('e008b_binding', 'e012_rolestate_qwen')]  # exclude proven-broken (-13.1, -5.6pp)
THINK = ['e017_think_qwen','e018_plain_think_qwen','e019_par_repro','e020_think_iso_retrieval',
         'e028_frame_qwen','e029_mschema_qwen','e030_online_repair','e030b_history_repair']
NOTHINK = [r for r in RUNS if r not in THINK]


def oracle_of(subset, correct, keys):
    n = sum(any(correct[k][r] for r in subset) for k in keys)
    return n, n/len(keys)


def main():
    data = {r: load(r) for r in RUNS}
    keys = set.intersection(*[set(d) for d in data.values()])
    keys = sorted(keys, key=lambda k: (int(k[0]), k[1]))
    print(f'{len(RUNS)} branches, {len(keys)} aligned turns\n')

    correct = defaultdict(dict)   # key -> {run: bool}
    for r, d in data.items():
        for k in keys:
            t = d[k]
            correct[k][r] = bool(ex_correct(t['pred_sql'], t['gold'], t['db_id']))

    # per-branch solo accuracy
    print('=== per-branch solo accuracy (sanity check vs known numbers) ===')
    for r in RUNS:
        acc = sum(correct[k][r] for k in keys) / len(keys)
        print(f'  {r:28s} {100*acc:5.2f}%')

    n_ever, oracle = oracle_of(RUNS, correct, keys)
    print(f'\n=== N-WAY UNION ORACLE, ALL {len(RUNS)} branches (incl. known-broken) ===')
    print(f'  ANY branch correct: {n_ever}/{len(keys)} = {100*oracle:.2f}%')

    nc, oc = oracle_of(CLEAN, correct, keys)
    print(f'\n=== CLEAN oracle, {len(CLEAN)} branches (excl. e008b -13.1pp, e012 -5.6pp known-broken) ===')
    print(f'  {nc}/{len(keys)} = {100*oc:.2f}%')

    nt, ot = oracle_of(THINK, correct, keys)
    print(f'\n=== THINK-family oracle, {len(THINK)} branches (all reasoning-config=think) ===')
    print(f'  {nt}/{len(keys)} = {100*ot:.2f}%')

    nn, on = oracle_of(NOTHINK, correct, keys)
    print(f'\n=== NO-THINK-family oracle, {len(NOTHINK)} branches ===')
    print(f'  {nn}/{len(keys)} = {100*on:.2f}%')

    n2, o2 = oracle_of(['e017_think_qwen','e014_iso_reason_qwen'], correct, keys)
    print(f'\n=== sanity check: e017 x e014 pairwise (should match P0-a 74.56) ===')
    print(f'  {n2}/{len(keys)} = {100*o2:.2f}%')

    # marginal contribution: oracle growth as branches are added greedily (which branches matter)
    remaining = set(keys)
    chosen = []
    cum = 0
    print('\n=== greedy incremental coverage (which branches actually add distinct value) ===')
    while remaining and len(chosen) < len(RUNS):
        best_r, best_gain = None, -1
        for r in RUNS:
            if r in chosen:
                continue
            gain = sum(correct[k][r] for k in remaining)
            if gain > best_gain:
                best_gain, best_r = gain, r
        chosen.append(best_r)
        newly = {k for k in remaining if correct[k][best_r]}
        remaining -= newly
        cum += len(newly)
        print(f'  +{best_r:26s} adds {len(newly):4d}  cum {cum:4d} ({100*cum/len(keys):.2f}%)')

    # best SINGLE branch for reference
    best_solo = max(RUNS, key=lambda r: sum(correct[k][r] for k in keys))
    solo_acc = sum(correct[k][best_solo] for k in keys) / len(keys)
    print(f'\nbest solo branch: {best_solo} = {100*solo_acc:.2f}%')
    print(f'N-way oracle headroom over best solo: +{100*(oracle-solo_acc):.2f}pp')

    # how many turns need >=2, >=3, >=5 branches agreeing correct (robustness of the "any" signal)
    n_correct_dist = Counter(sum(correct[k].values()) for k in keys)
    run_votes(data, keys)
    trigger_gated_vote(data, keys)

    print('\n=== distribution: how many of the 19 branches got each turn right ===')
    for c in sorted(n_correct_dist):
        print(f'  {c:2d} branches correct: {n_correct_dist[c]:4d} turns')


def vote_denotation(subset, data, keys):
    """Majority vote by execution denotation across `subset` branches; tie -> prefer the earlier
    (higher-priority) branch in `subset` order (source-trust tiebreak, matches e021 precedent).
    Non-executable SQL is excluded from voting (execution filter)."""
    from t2sql import executor
    from collections import Counter as C
    def deno(sql, db):
        if not sql: return None
        ex = executor.run(sql, db)
        if ex.status != 'ok': return None
        o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
        return frozenset(tuple(r[i] for i in o) for r in ex.rows)
    ok = 0
    for k in keys:
        db = data[subset[0]][k]['db_id']
        cands = [(r, data[r][k]['pred_sql']) for r in subset]
        dens = [(r, s, deno(s, db)) for r, s in cands]
        executable = [(r, s, d) for r, s, d in dens if d is not None]
        pool = executable if executable else dens
        cnt = C(d for _, _, d in pool)
        best_d, best_n = cnt.most_common(1)[0]
        winners = [r for r, s, d in pool if d == best_d]
        winner_r = next(r for r in subset if r in winners)   # tie -> subset priority order
        winner_sql = next(s for r, s, d in pool if r == winner_r)
        ok += ex_correct(winner_sql, data[subset[0]][k]['gold'], db)
    return ok / len(keys)


def run_votes(data, keys):
    diverse5 = ['e030b_history_repair', 'e014_iso_reason_qwen', 'e008a_state_hist',
                'e017_think_qwen', 'e020_think_iso_retrieval']
    diverse3 = ['e030b_history_repair', 'e014_iso_reason_qwen', 'e017_think_qwen']
    top2 = ['e030b_history_repair', 'e014_iso_reason_qwen']
    print('\n=== DETERMINISTIC denotation-majority vote (execution-filtered, no training) ===')
    for name, subset in [('top2 (e030b,e014)', top2), ('diverse3', diverse3), ('diverse5', diverse5)]:
        acc = vote_denotation(subset, data, keys)
        solo = max(sum(bool(ex_correct(data[r][k]['pred_sql'], data[r][k]['gold'], data[r][k]['db_id'])) for k in keys) for r in subset) / len(keys)
        print(f'  {name:24s} vote={100*acc:5.2f}%   best-solo-in-set={100*solo:5.2f}%   delta={100*(acc-solo):+.2f}pp')


def trigger_gated_vote(data, keys, top_frac=0.2):
    """User's refined point-5 proposal: cheap e030b greedy on low-risk turns; diverse5
    denotation-vote ONLY on the top-risk turns per the e024 trigger (AUC 0.711, live 65% precision).
    Reuses the exact trigger already fit in e025/e026's fit_models() -- zero new training."""
    import numpy as np
    sys.path.insert(0, 'src/experiments/e024_error_mining')
    sys.path.insert(0, 'src/experiments/e025_targeted_regen')
    from mine import features, load_run
    from run import fit_models
    fkeys, (mu, sd, w, b), _typing = fit_models()
    base_run = load_run('src/runs/e030b_history_repair')   # (trace, prev_pred_sql) pairs, dev
    idx = {(t['dialog_id'], t['turn_id']): i for i, (t, _) in enumerate(base_run)}
    X = np.array([[features(t, p)[k] for k in fkeys] for t, p in base_run])
    scores = ((X - mu) / sd) @ w + b
    order = np.argsort(-scores)
    n_top = int(top_frac * len(base_run))
    risky = set()
    for i in order[:n_top]:
        t, _ = base_run[i]
        risky.add((t['dialog_id'], t['turn_id']))

    diverse5 = ['e030b_history_repair', 'e014_iso_reason_qwen', 'e008a_state_hist',
                'e017_think_qwen', 'e020_think_iso_retrieval']
    from t2sql import executor
    from collections import Counter as C
    def deno(sql, db):
        if not sql: return None
        ex = executor.run(sql, db)
        if ex.status != 'ok': return None
        o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
        return frozenset(tuple(r[i] for i in o) for r in ex.rows)

    base_ok = vote_ok = 0
    for k in keys:
        base_t = data['e030b_history_repair'][k]
        base_ok += ex_correct(base_t['pred_sql'], base_t['gold'], base_t['db_id'])
        if k not in risky:
            vote_ok += ex_correct(base_t['pred_sql'], base_t['gold'], base_t['db_id'])
            continue
        db = base_t['db_id']
        cands = [(r, data[r][k]['pred_sql']) for r in diverse5]
        dens = [(r, s, deno(s, db)) for r, s in cands]
        executable = [(r, s, d) for r, s, d in dens if d is not None]
        pool = executable if executable else dens
        cnt = C(d for _, _, d in pool)
        best_d, _ = cnt.most_common(1)[0]
        winners = [r for r, s, d in pool if d == best_d]
        winner_r = next(r for r in diverse5 if r in winners)
        winner_sql = next(s for r, s, d in pool if r == winner_r)
        vote_ok += ex_correct(winner_sql, base_t['gold'], db)

    print(f'\n=== TRIGGER-GATED vote (top {100*top_frac:.0f}% risky -> diverse5 vote; rest -> e030b greedy) ===')
    print(f'  base e030b greedy everywhere: {100*base_ok/len(keys):.2f}%')
    print(f'  trigger-gated                : {100*vote_ok/len(keys):.2f}%   '
          f'delta={100*(vote_ok-base_ok)/len(keys):+.2f}pp   (risky turns: {n_top})')


if __name__ == '__main__':
    main()
