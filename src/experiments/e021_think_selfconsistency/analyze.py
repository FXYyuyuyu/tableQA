#!/usr/bin/env python3
"""e021 precheck: does think produce REAL sampling diversity, and does denotation-majority voting
beat greedy?

Why revisit a ledger-dead direction: the "temperature sampling is dead" verdict rests on e011
(distinct denotation 1.22 of 9, online oracle 66%) — measured on the **no-think** Qwen3-8B. P0-a then
showed that **reasoning-mode differences are the one real source of divergence** (42-46% specific
errors vs 28% for prompt-format differences). If the reasoning chain itself creates diversity, the
premise e011 died on has changed. This is the only ledger-dead path whose premise moved.

Voting is also NOT an arbiter: denotation-majority is a deterministic rule with no LLM judge, so the
self-preference failure that killed G1's comparators cannot apply.

Reports, on the greedy-committed history (candidates never enter history -> reliable oracle, e011's design):
  * diversity: distinct denotations per turn (e011 baseline: 1.22/9)
  * greedy accuracy (the incumbent)
  * denotation-majority vote accuracy  <- the implementable rule
  * oracle over {greedy} u candidates  (upper bound)

PRE-REGISTERED GATE (60 dialogs = KILL-ONLY per protocol; a small sample may kill, never establish):
  vote - greedy >= +1.5pp AND distinct denotations >= 2.0  -> full-dev run justified; else DEAD.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.getcwd())
from t2sql import executor
from t2sql.genutil import ex_correct

RUN = 'src/runs/e021_think_selfcons_precheck/traces.jsonl'


def deno(sql, db):
    if not sql:
        return None
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return None
    o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)


def main():
    turns = [json.loads(l) for l in open(RUN, encoding='utf-8') if l.strip()]
    n = len(turns)
    greedy_ok = vote_ok = oracle_ok = 0
    distinct_counts = []
    vote_changed = vote_won = vote_lost = 0

    for t in turns:
        db, gold, g = t['db_id'], t['gold'], t['pred_sql']
        cands = [c for c in (t.get('candidates') or []) if c]
        pool = [g] + cands

        # group by denotation; None (execution error) is its own bucket per-sql (never votes together)
        buckets = {}
        for s in pool:
            d = deno(s, db)
            key = d if d is not None else ('ERR', s)
            buckets.setdefault(key, []).append(s)
        distinct_counts.append(len(buckets))

        cg = ex_correct(g, gold, db)
        greedy_ok += cg

        # denotation-majority; tie -> keep greedy (source trust, the honest default)
        best = max(buckets.values(), key=len)
        gd = deno(g, db)
        gkey = gd if gd is not None else ('ERR', g)
        winner = g if len(buckets.get(gkey, [])) == len(best) else best[0]
        cv = ex_correct(winner, gold, db)
        vote_ok += cv
        if winner != g:
            vote_changed += 1
            vote_won += (cv and not cg)
            vote_lost += (cg and not cv)

        oracle_ok += any(ex_correct(s, gold, db) for s in pool)

    avg_d = sum(distinct_counts) / n
    k = len(turns[0].get('candidates') or []) + 1
    print(f'turns={n}  pool size={k} (greedy + {k-1} sampled)')
    print(f'\n=== diversity ===')
    print(f'  distinct denotations per turn: {avg_d:.2f} / {k}   '
          f'(e011 no-think baseline: 1.22 / 9)')
    print(f'  histogram: {dict(sorted(Counter(distinct_counts).items()))}')
    print(f'\n=== accuracy (test-suite EX) ===')
    print(f'  greedy (incumbent)      : {100*greedy_ok/n:.2f}%')
    print(f'  denotation-majority vote: {100*vote_ok/n:.2f}%   (Δ {100*(vote_ok-greedy_ok)/n:+.2f}pp)')
    print(f'  oracle (upper bound)    : {100*oracle_ok/n:.2f}%')
    print(f'  vote overrode greedy on {vote_changed} turns: won {vote_won}, lost {vote_lost}')

    d_vote = (vote_ok - greedy_ok) / n
    g1 = d_vote >= 0.015
    g2 = avg_d >= 2.0
    print(f'\n=== PRE-REGISTERED GATE (60 dlg = KILL-ONLY) ===')
    print(f'  vote-greedy {100*d_vote:+.2f}pp >= +1.5pp : {"PASS" if g1 else "FAIL"}')
    print(f'  distinct denotations {avg_d:.2f} >= 2.0  : {"PASS" if g2 else "FAIL"}')
    print(f'  -> {"full-dev run JUSTIFIED" if (g1 and g2) else "DEAD (ledger confirmed under think)"}')


if __name__ == '__main__':
    main()
