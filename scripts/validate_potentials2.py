#!/usr/bin/env python3
"""
[NEW] Discrimination test for the redesigned potentials (t2sql/potentials.py) on a trellis.

For each candidate we compute every potential, then measure WITHIN-QUESTION discrimination: does the
potential rank EX-correct candidates below (lower energy) EX-wrong ones? We report a within-turn AUC
(averaged over turns that have both a correct and a wrong candidate) — the metric that actually
matters for selection. AUC>0.5 = the potential pulls correct candidates up; ~0.5 = no signal.

No API. Usage:
    python scripts/validate_potentials2.py --trellis log/.../pipeline_greedy_n150/trellis.json
"""
import argparse
import json
import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, schema as schema_mod, ranking, potentials


def turn_auc(vals, correct):
    """AUC that a WRONG candidate has HIGHER energy than a CORRECT one, within this turn.
    (energy is 'wrongness', so correct should be lower.) Returns None if not both classes present."""
    pos = [v for v, c in zip(vals, correct) if not c]   # wrong (should be higher)
    neg = [v for v, c in zip(vals, correct) if c]        # correct (should be lower)
    if not pos or not neg:
        return None
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p > n: wins += 1
            elif p == n: ties += 1
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trellis', required=True)
    a = ap.parse_args()
    trellis = json.load(open(a.trellis, encoding='utf-8'))
    SCH = schema_mod.load()

    # potential name -> list of per-turn AUCs
    POTS = ['cons_from', 'cons_pred', 'cons_agg', 'cons_proj', 'cons_deno',
            'exist', 'agg_group', 'domain', 'type', 'carry', 'tabcont', 'xmodel']
    aucs = {p: [] for p in POTS}
    n_turns = both = 0

    for did, dlg in trellis.items():
        db = dlg['db_id']
        sch = SCH.get(db, {'tables': set(), 'cols': set(), 'col_type': {}, 'by_tab': {}})
        turns = dlg['turns']
        for t, turn in enumerate(turns):
            cands = turn['candidates']
            if len(cands) < 2:
                continue
            n_turns += 1
            prev_state = None
            if t >= 1 and turns[t - 1]['candidates']:
                pc = turns[t - 1]['candidates'][turns[t - 1]['selected_idx']]
                prev_state = state_mod.extract(pc['sql'], executor.run(pc['sql'], db))
            for c in cands:
                c['db_id'] = db
                ex = executor.run(c['sql'], db)
                c['_state'] = state_mod.extract(c['sql'], ex)
                c['_ex'] = ex
            comp = potentials.component_consensus(cands)
            sc = ranking.self_consistency_energy(cands)
            xm = ranking.cross_model_energy(cands)
            corr = [bool(c['correct']) for c in cands]

            feats = {
                'cons_from':  [comp[id(c)]['from'] for c in cands],
                'cons_pred':  [comp[id(c)]['pred'] for c in cands],
                'cons_agg':   [comp[id(c)]['agg'] for c in cands],
                'cons_proj':  [comp[id(c)]['proj'] for c in cands],
                'cons_deno':  [sc[id(c)] for c in cands],
                'exist':      [potentials.phi_exist(c['_state'], sch) for c in cands],
                'agg_group':  [potentials.phi_agg_group(c['_state']) for c in cands],
                'domain':     [potentials.phi_domain(c['_state'], db, sch) for c in cands],
                'type':       [potentials.phi_type(turn['utterance'], c['_state'], c['_ex'], sch) for c in cands],
                'carry':      [potentials.phi_carry(c['_state'], prev_state) for c in cands],
                'tabcont':    [potentials.phi_tabcont(c['_state'], prev_state) for c in cands],
                'xmodel':     [xm[id(c)] for c in cands],
            }
            has_both = any(corr) and not all(corr)
            both += has_both
            for p in POTS:
                au = turn_auc(feats[p], corr)
                if au is not None:
                    aucs[p].append(au)

    print(f'trellis: {len(trellis)} dialogs, {n_turns} multi-cand turns, {both} with both correct&wrong\n')
    print('within-turn AUC (correct ranked below wrong; >0.5 = pulls correct UP):')
    print(f'  {"potential":<12}{"AUC":>7}{"n_turns":>9}')
    for p in sorted(POTS, key=lambda p: -mean(aucs[p]) if aucs[p] else 0):
        if aucs[p]:
            tag = '  <-- discriminates' if mean(aucs[p]) >= 0.55 else ('  (weak)' if mean(aucs[p]) >= 0.52 else '')
            print(f'  {p:<12}{mean(aucs[p]):7.3f}{len(aucs[p]):>9}{tag}')
    print('\nKeep potentials with AUC>=0.55 for the learned reranker; ~0.50 = drop.')


if __name__ == '__main__':
    main()
