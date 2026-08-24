#!/usr/bin/env python3
"""G1 step 1: DETERMINISTIC arbitration of the dual-model disagreement region (zero API).

Setting (from G0'): run deepseek temp-0 (greedy pick) + qwen temp-0 per turn (2x cost). On the
~19% of turns where their DENOTATIONS disagree, an arbiter must choose. Baselines on the fired
turns of pipeline_greedy_n150: keep-ds 23% | MBR(all-10) 33% | src-capped 35% | trust-qwen 51% |
pool-oracle 77%. GATE: beat 51%.

This script tests arbitration with DETERMINISTIC evidence only (all previously-validated-alive
or high-precision potentials; no LLM):
  exec asym   : one side exec-errors / returns empty while the other is ok -> prefer ok
  phi_exist   : nonexistent table/col
  phi_domain  : '=' literal outside the column's value domain (V2)
  phi_agg_group, phi_proj (convention), and cross-turn vs the COMMITTED history state:
  phi_carry (prior predicates dropped), phi_tabcont (focus-table discontinuity).
Decision = argmin(energy); TIE -> qwen (source prior; the thing to beat is ALWAYS-qwen).

Reports: pair-oracle (either temp-0 correct), arbiter accuracy on fired turns, how often the
verdict differs from always-qwen (and its win/loss there), per-feature fire counts, and the
full-pool variant (energy over all 10 candidates + qwen-prior tiebreak).

Usage: python scripts/g1_arbiter.py
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, schema as schema_mod, potentials, ranking

TRELLIS = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
           'pipeline_greedy_n150/trellis.json')

W = {'exec_err': 2.0, 'empty': 0.5, 'exist': 2.0, 'domain': 1.5, 'agg': 0.5,
     'proj': 1.0, 'carry': 0.5, 'tabcont': 0.5}


def deno(ex):
    if ex.status != 'ok':
        return None
    o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)


def energy(cand, q, db, sch, prev_state, feats):
    ex = executor.run(cand['sql'], db)
    st = state_mod.extract(cand['sql'], ex)
    e = 0.0
    def add(name, val):
        nonlocal e
        if val > 0:
            feats[name] += 1
            e += W[name] * val
    add('exec_err', 1.0 if ex.status != 'ok' else 0.0)
    add('empty', 1.0 if (ex.status == 'ok' and ex.n_rows == 0) else 0.0)
    add('exist', potentials.phi_exist(st, sch))
    add('domain', potentials.phi_domain(st, db, sch))
    add('agg', potentials.phi_agg_group(st))
    add('proj', potentials.phi_proj(q, st))
    add('carry', potentials.phi_carry(st, prev_state))
    add('tabcont', potentials.phi_tabcont(st, prev_state))
    return e


def main():
    tr = json.load(open(TRELLIS, encoding='utf-8'))
    SCH = schema_mod.load()
    fired = []
    for did, dlg in tr.items():
        db = dlg['db_id']
        prev_state = None
        for turn in dlg['turns']:
            cands = [dict(x, db_id=db) for x in turn['candidates']]
            g = cands[0]
            qw = next((x for x in cands if x['source'] == 'qwen3.7-max'), None)
            if qw is not None and deno(executor.run(g['sql'], db)) != deno(executor.run(qw['sql'], db)):
                fired.append({'db': db, 'q': turn['utterance'], 'ds': g, 'qw': qw,
                              'pool': cands, 'prev': prev_state})
            sel = cands[turn.get('selected_idx', 0)]
            prev_state = state_mod.extract(sel['sql'], executor.run(sel['sql'], db))

    n = len(fired)
    pair_oracle = sum(1 for f in fired if f['ds']['correct'] or f['qw']['correct'])
    print(f'fired turns: {n}   pair-oracle (either temp-0 correct): {pair_oracle}/{n} '
          f'({100*pair_oracle/n:.0f}%)   [pool-oracle was 77%]')

    # ---- pairwise deterministic arbiter ----
    feats = Counter()
    ok = 0; diff_from_qwen = 0; diff_win = 0; diff_loss = 0
    for f in fired:
        sch = SCH.get(f['db'], {})
        e_ds = energy(f['ds'], f['q'], f['db'], sch, f['prev'], feats)
        e_qw = energy(f['qw'], f['q'], f['db'], sch, f['prev'], feats)
        pick = f['ds'] if e_ds < e_qw else f['qw']          # tie -> qwen
        ok += bool(pick['correct'])
        if pick is f['ds']:
            diff_from_qwen += 1
            if f['ds']['correct'] and not f['qw']['correct']: diff_win += 1
            if f['qw']['correct'] and not f['ds']['correct']: diff_loss += 1
    print(f'\nPAIRWISE deterministic arbiter: {ok}/{n} ({100*ok/n:.0f}%)   '
          f'[gate: beat always-qwen 51%]')
    print(f'  verdicts differing from always-qwen: {diff_from_qwen} '
          f'(won {diff_win}, lost {diff_loss})')
    print(f'  feature fire counts (both sides): {dict(feats)}')

    # ---- full-pool variant: deterministic energy over all 10 + qwen-prior tiebreak ----
    ok_pool = 0
    for f in fired:
        sch = SCH.get(f['db'], {})
        scored = []
        for c in f['pool']:
            e = energy(c, f['q'], f['db'], sch, f['prev'], Counter())
            prior = 0.0 if str(c['source']).startswith('qwen') else 0.01   # qwen tiebreak
            scored.append((e + prior, c))
        scored.sort(key=lambda x: x[0])
        ok_pool += bool(scored[0][1]['correct'])
    print(f'FULL-POOL deterministic (10 cands + qwen prior): {ok_pool}/{n} ({100*ok_pool/n:.0f}%)')


if __name__ == '__main__':
    main()
