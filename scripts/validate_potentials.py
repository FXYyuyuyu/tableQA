#!/usr/bin/env python3
"""
[NEW] P1 de-risking experiment: do the evidence potentials SEPARATE EX-pass from EX-fail on the
EXISTING single predictions (no API, no candidates)?

If a potential has signal here, it will help the energy decoder rank correct trajectories lower.
If φ_ground separates much better than φ_valid, the M2 finding ("type grounding is irreplaceable")
becomes a property of the energy model, before we spend any API generating candidates.

Reports per-potential: mean energy on fail vs pass, AUC = P(E_fail > E_pass), and flag
precision/recall at energy>0.

Usage: python scripts/validate_potentials.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, schema as schema_mod, state as state_mod, evidence, transition

LOG = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'


def auc(fail_vals, pass_vals):
    """P(E_fail > E_pass) + 0.5*ties.  fail is the positive class (should be higher energy)."""
    if not fail_vals or not pass_vals:
        return float('nan')
    pass_sorted = sorted(pass_vals)
    import bisect
    n = len(pass_sorted)
    tot = 0.0
    for v in fail_vals:
        lo = bisect.bisect_left(pass_sorted, v)
        hi = bisect.bisect_right(pass_sorted, v)
        tot += lo + 0.5 * (hi - lo)            # #(pass < v) + 0.5*#(pass == v)
    return tot / (len(fail_vals) * n)


def report(name, rows):
    fail = [e for e, lab in rows if lab]
    pas = [e for e, lab in rows if not lab]
    a = auc(fail, pas)
    mf = sum(fail) / len(fail) if fail else 0
    mp = sum(pas) / len(pas) if pas else 0
    # flag at energy>0
    tp = sum(1 for e, lab in rows if e > 0 and lab)
    fp = sum(1 for e, lab in rows if e > 0 and not lab)
    flagged = tp + fp
    prec = tp / flagged if flagged else 0
    rec = tp / len(fail) if fail else 0
    print(f'  {name:<10} AUC={a:.3f}  mean(fail)={mf:.3f} mean(pass)={mp:.3f}  '
          f'| flag@>0: P={prec*100:.0f}% R={rec*100:.0f}% ({tp}/{flagged})')


def main():
    detailed = json.load(open(os.path.join(LOG, 'detailed.json'), encoding='utf-8'))
    ex_fail = {(e['dialog_id'], e['turn_id']) for e in
               json.load(open(os.path.join(LOG, 'errors.json'), encoding='utf-8')) if e.get('ex_fail')}
    sch = schema_mod.load()

    rows = {'valid': [], 'ground': [], 'trans': [], 'E_sum': []}
    n = 0
    for did_str, dlg in detailed.items():
        did = int(did_str)
        db = dlg['db_id']
        turns = dlg['turns']
        prev_state = None
        for t, turn in enumerate(turns):
            tid = turn['turn_id']
            lab = (did, tid) in ex_fail
            ex = executor.run(turn['pred'], db)
            st = state_mod.extract(turn['pred'], ex)
            pv = evidence.phi_valid(ex)
            pg = evidence.phi_ground(turn['utterance'], ex)
            if t >= 1 and prev_state is not None:
                move = transition.classify(turn['utterance'])
                pt = evidence.phi_trans(move, prev_state, st, turn['pred'])
            else:
                pt = 0.0
            rows['valid'].append((pv, lab))
            rows['ground'].append((pg, lab))
            rows['trans'].append((pt, lab))
            rows['E_sum'].append((pv + pg + pt, lab))
            prev_state = st
            n += 1

    print(f'turns scored: {n}  (EX-fail {sum(1 for _,l in rows["valid"] if l)}, '
          f'EX-pass {sum(1 for _,l in rows["valid"] if not l)})')
    print('AUC>0.5 means higher energy correlates with EX-fail (good separator):\n')
    for name in ['valid', 'ground', 'trans', 'E_sum']:
        report(name, rows[name])
    print('\nInterpretation: φ_valid should be WEAK (~chance), φ_ground the workhorse; '
          'E_sum should beat each alone if the potentials are complementary.')


if __name__ == '__main__':
    main()
