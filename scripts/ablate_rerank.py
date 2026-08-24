#!/usr/bin/env python3
"""
[NEW] FAIR per-layer ablation on a shared PREDICTED-history trellis (from run_pipeline.py).

All configs re-rank the SAME candidates (same context, same models per turn), so each Δ isolates
exactly one signal. The 6-config ladder (user-specified):
  1 greedy           (idx 0; pure local baseline)
  2 selfcons         (+ Layer-1: execution self-consistency)
  3 selfcons+xmodel  (+ cross-model evidence; all intra-turn signals)
  4 selfcons+φ_trans (+ Layer-2 forward: consistency vs the SELECTED prior)
  5 ...+φ_ground     (+ grounding; full forward)
  6 trajectory       (global Viterbi + backtracking; Layer-3 forward proxy)

Also reports (user asks): per-turn oracle coverage + whole-dialogue oracle-PATH existence (IM
ceiling), per-source/UNION oracle; the φ_trans coverage/variance/discrimination diagnostic; and the
WRONG-PRIOR discrimination — given the SELECTED prior is EX-wrong, the φ_trans cost gap between
correct and wrong current candidates.

ASSERTION GATE: refuses to print Layer 2/3 (φ_trans) results unless history_policy == 'predicted',
so the teacher-forced-gold flaw cannot silently recur.

Usage: python scripts/ablate_rerank.py --trellis log/.../pipeline_greedy_n150/trellis.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, evidence, transition, ranking


def annotate_turn(cands, db, utt, move, prev_state):
    """Attach component energies + state to each candidate of one turn."""
    for c in cands:
        c['db_id'], c['utterance'] = db, utt
    sc = ranking.self_consistency_energy(cands)
    xm = ranking.cross_model_energy(cands)
    for c in cands:
        ex = executor.run(c['sql'], db)
        st = state_mod.extract(c['sql'], ex)
        c['_state'] = st
        c['_sc'] = sc[id(c)]
        c['_xm'] = xm[id(c)]
        c['_ground'] = evidence.phi_ground(utt, ex)
        c['_trans'] = evidence.phi_trans(move, prev_state, st, c['sql']) if prev_state is not None else 0.0
    return cands


# config -> per-candidate energy (lower = picked). greedy handled specially (idx 0).
CONFIGS = {
    'selfcons':         lambda c: c['_sc'],
    'sc+xmodel':        lambda c: c['_sc'] + c['_xm'],
    'sc+trans':         lambda c: c['_sc'] + c['_trans'],
    'sc+trans+ground':  lambda c: c['_sc'] + c['_trans'] + c['_ground'],
}
LADDER = ['greedy', 'selfcons', 'sc+xmodel', 'sc+trans', 'sc+trans+ground', 'trajectory']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trellis', required=True)
    a = ap.parse_args()
    trellis = json.load(open(a.trellis, encoding='utf-8'))

    # ---- assertion gate ----
    policies = {d.get('history_policy', 'unknown') for d in trellis.values()}
    predicted = policies == {'predicted'}
    print(f'dialogs={len(trellis)}  history_policy={policies}  '
          f'{"OK (predicted)" if predicted else "*** NOT predicted: Layer 2/3 numbers SUPPRESSED ***"}')

    qm = {c: [] for c in LADDER}                 # per-turn EX
    im = {c: [] for c in LADDER}                 # dialogue all-correct
    # oracle
    n_turns = 0
    orc_turn = []
    src_orc = defaultdict(list)
    # phi_trans diagnostics
    move_cnt = Counter()
    diag = {'checkable': 0, 'vary': 0, 'sat_c': 0, 'sat_t': 0, 'vio_c': 0, 'vio_t': 0}
    # wrong-prior discrimination
    wp_gaps = []                                 # mean φ_trans(correct) − mean φ_trans(wrong) when prior wrong
    wp_turns = 0

    for did, dlg in trellis.items():
        db = dlg['db_id']
        turns = dlg['turns']
        dialog_ok = {c: True for c in LADDER}
        traj_turns = []
        for t, turn in enumerate(turns):
            cands = turn['candidates']
            if not cands:
                continue
            n_turns += 1
            # selected prior (the realistic, possibly-WRONG carried prior)
            prev_state, prev_correct = None, None
            if t >= 1 and turns[t - 1]['candidates']:
                pcand = turns[t - 1]['candidates'][turns[t - 1]['selected_idx']]
                prev_state = state_mod.extract(pcand['sql'], executor.run(pcand['sql'], db))
                prev_correct = bool(pcand['correct'])
            move = transition.classify(turn['utterance'])
            move_cnt[move] += 1
            annotate_turn(cands, db, turn['utterance'], move, prev_state)

            # ---- ranking configs ----
            picks = {'greedy': 0}
            for cfg, keyfn in CONFIGS.items():
                picks[cfg] = min(range(len(cands)), key=lambda i: (keyfn(cands[i]), i))
            for cfg, idx in picks.items():
                ok = bool(cands[idx]['correct'])
                qm[cfg].append(ok); dialog_ok[cfg] &= ok
            traj_turns.append({'cands': cands, 'move': move})

            # ---- oracle ----
            orc_turn.append(1.0 if any(c['correct'] for c in cands) else 0.0)
            bysrc = defaultdict(list)
            for c in cands:
                bysrc[str(c['source']).split('+')[0]].append(c['correct'])
            for s, rl in bysrc.items():
                src_orc[s].append(1.0 if any(rl) else 0.0)
            src_orc['UNION'].append(1.0 if any(c['correct'] for c in cands) else 0.0)

            # ---- φ_trans diagnostics + wrong-prior discrimination (gated) ----
            if predicted and prev_state is not None:
                phis = []
                for c in cands:
                    ck, vio = transition.invariant(move, prev_state, c['_state'], c['sql'])
                    phis.append((ck, vio, c['correct']))
                if any(p[0] for p in phis):
                    diag['checkable'] += 1
                if len(set((1 if (ck and vio) else 0) for ck, vio, _ in phis)) > 1:
                    diag['vary'] += 1
                    for ck, vio, corr in phis:
                        if ck:
                            if vio: diag['vio_t'] += 1; diag['vio_c'] += corr
                            else:   diag['sat_t'] += 1; diag['sat_c'] += corr
                if prev_correct is False:
                    cc = [c['_trans'] for c in cands if c['correct']]
                    wc = [c['_trans'] for c in cands if not c['correct']]
                    if cc and wc:
                        wp_gaps.append(mean(cc) - mean(wc)); wp_turns += 1

        # ---- trajectory (global Viterbi) for this dialog ----
        if traj_turns:
            for tt in traj_turns:
                for c in tt['cands']:
                    c['_traj'] = c['_sc'] + c['_ground']
            path = ranking.viterbi_base(traj_turns, {'trans': 1.0}, base_key='_traj')
            tr_ok = True
            for t, jidx in enumerate(path):
                ok = bool(traj_turns[t]['cands'][jidx]['correct'])
                qm['trajectory'].append(ok); tr_ok &= ok
            dialog_ok['trajectory'] = tr_ok
        for c in LADDER:
            im[c].append(1.0 if dialog_ok[c] else 0.0)

    # ======================================================== report
    def pct(x): return f'{100*mean(x):.1f}%' if x else 'n/a'
    print(f'\nturns={n_turns}  moves={dict(move_cnt)}')
    print('\n=== 6-config FAIR ablation (same candidates per turn) ===')
    print(f'  {"config":<18}{"QM-EX(turn)":>13}{"IM-EX(dialogue)":>17}')
    for c in LADDER:
        print(f'  {c:<18}{pct(qm[c]):>13}{pct(im[c]):>17}')

    print('\n=== ORACLE (user #3) ===')
    print(f'  per-turn coverage (>=1 correct in K): {pct(orc_turn)}')
    path_exist = []
    for did, dlg in trellis.items():
        ok = all(any(c['correct'] for c in t['candidates']) for t in dlg['turns'] if t['candidates'])
        path_exist.append(1.0 if ok else 0.0)
    print(f'  whole-dialogue oracle-PATH existence (IM ceiling): {pct(path_exist)}')
    for s in sorted(src_orc):
        print(f'    source {s:<16} oracle {pct(src_orc[s])}')

    if predicted:
        print('\n=== φ_trans diagnostic (predicted-history, vs SELECTED prior) ===')
        print(f'  checkable turns: {diag["checkable"]}/{n_turns}  variance turns: {diag["vary"]}/{n_turns}')
        if diag['sat_t'] or diag['vio_t']:
            print(f'  satisfy-correct {diag["sat_c"]}/{diag["sat_t"]}  vs  violate-correct {diag["vio_c"]}/{diag["vio_t"]}')
        print('\n=== WRONG-PRIOR discrimination (user #4) ===')
        print(f'  turns with EX-wrong selected prior (both correct & wrong cands present): {wp_turns}')
        if wp_gaps:
            below = sum(1 for g in wp_gaps if g > 0)
            print(f'  mean φ_trans(correct)−φ_trans(wrong): {mean(wp_gaps):+.3f}   '
                  f'(>0 on {below}/{len(wp_gaps)} turns)')
            print('  >0 means correct cands cost MORE (inconsistent w/ wrong prior) = backward-revision signal')
        else:
            print('  no qualifying turns (no wrong-prior turn had both correct & wrong candidates)')
    else:
        print('\n[gate] φ_trans / wrong-prior / trajectory results SUPPRESSED — pool is not predicted-history.')


if __name__ == '__main__':
    main()
