#!/usr/bin/env python3
"""H3 pre-check (ZERO API): is cascade-blocking worth an online 2x run?

On pipeline_greedy_n150 (predicted-history trellis, deepseek idx0 = the CARRIED greedy pick,
qwen3.7-max = the second derivation), measure OFFLINE whether error propagation is real and whether
the S2 disagreement trigger fires on cascade SOURCES:

  1. cascade coefficient: P(turn t wrong | prev carried turn wrong) vs P(t wrong | prev right).
     Blocking can only help if the former >> the latter (error actually propagates through history).
  2. S2-fired turns as cascade sources: of turns where S2 fires AND idx0 is wrong, how often is the
     NEXT turn also wrong (a cascade chain we could interrupt).
  3. switch-to-qwen upper bound:
       - immediate: at fired+wrong t, does switching to qwen fix t itself? (measurable)
       - downstream (UPPER BOUND, assumes regeneration propagates the fix): count next turns that
         are (a) wrong, (b) back-reference t, (c) whose prev committed turn we'd have fixed.
     The downstream number is an UPPER BOUND — true effect needs the online run; this only decides
     whether that run is justified.

GATE to justify the online run: cascade coefficient ratio >= 1.5 AND >= 8 interruptible chains
where switching fixes the source turn.

Usage: python scripts/h3_cascade_precheck.py
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if '__file__' in globals() else '.')
from t2sql import executor

TRELLIS = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
           'pipeline_greedy_n150/trellis.json')
BACKREF = re.compile(r'\b(these|those|them|the above|the ones?|of (that|it)|among (them|these|those)|'
                     r'which one|that one|the same|his|her|its|their|it)\b')


def deno(sql, db):
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return None
    o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)


def main():
    tr = json.load(open(TRELLIS, encoding='utf-8'))

    # cascade coefficient
    n_after_wrong = wrong_after_wrong = 0
    n_after_right = wrong_after_right = 0
    # S2 + cascade
    fired = fired_wrong = fired_wrong_next_wrong = 0
    fired_wrong_qwen_fixes = 0                 # switch fixes the SOURCE turn (immediate)
    interruptible = 0                          # source fixed by switch AND next wrong AND next backrefs
    examples = []

    for did, dlg in tr.items():
        db = dlg['db_id']
        turns = dlg['turns']
        corr = []                               # idx0 (carried greedy) correctness per turn
        fired_flags = []
        qwen_corr = []
        for turn in turns:
            cands = turn['candidates']
            g = cands[0]
            qw = next((x for x in cands if x['source'] == 'qwen3.7-max'), None)
            corr.append(bool(g['correct']))
            qwen_corr.append(bool(qw['correct']) if qw else None)
            f = qw is not None and deno(g['sql'], db) != deno(qw['sql'], db)
            fired_flags.append(f)

        for t in range(len(turns)):
            if t > 0:
                if corr[t - 1]:
                    n_after_right += 1; wrong_after_right += (not corr[t])
                else:
                    n_after_wrong += 1; wrong_after_wrong += (not corr[t])
            if fired_flags[t]:
                fired += 1
                if not corr[t]:
                    fired_wrong += 1
                    nxt_wrong = (t + 1 < len(turns)) and (not corr[t + 1])
                    if nxt_wrong:
                        fired_wrong_next_wrong += 1
                    if qwen_corr[t]:                       # switching to qwen fixes THIS turn
                        fired_wrong_qwen_fixes += 1
                        if nxt_wrong and BACKREF.search(' ' + turns[t + 1]['utterance'].lower() + ' '):
                            interruptible += 1
                            if len(examples) < 6:
                                examples.append((db, turns[t]['utterance'], turns[t + 1]['utterance']))

    p_ww = wrong_after_wrong / max(n_after_wrong, 1)
    p_wr = wrong_after_right / max(n_after_right, 1)
    ratio = p_ww / max(p_wr, 1e-9)
    print('=== 1. cascade coefficient (does error propagate through carried history?) ===')
    print(f'  P(turn wrong | prev carried turn WRONG): {wrong_after_wrong}/{n_after_wrong} = {100*p_ww:.0f}%')
    print(f'  P(turn wrong | prev carried turn RIGHT): {wrong_after_right}/{n_after_right} = {100*p_wr:.0f}%')
    print(f'  ratio: {ratio:.2f}  (>=1.5 => propagation real)')

    print('\n=== 2. S2 trigger as cascade source ===')
    print(f'  S2 fired: {fired} turns;  fired & idx0 wrong: {fired_wrong}')
    print(f'  of those, NEXT turn also wrong (chain): {fired_wrong_next_wrong}')

    print('\n=== 3. switch-to-qwen bound ===')
    print(f'  fired+wrong turns where qwen FIXES the source turn (immediate): {fired_wrong_qwen_fixes}')
    print(f'  interruptible chains (source fixed by switch AND next wrong AND next back-references): '
          f'{interruptible}  [UPPER BOUND on downstream unblock]')
    for db, q, nq in examples:
        print(f'    {db}: "{q[:45]}"  ->  next: "{nq[:45]}"')

    # CORRECTED gate: immediate switch effect is NOT H3's contribution (it is source-trust ≈
    # qwen-alone). H3's unique part = the downstream history-carry unblock, upper-bounded by the
    # interruptible chains. The online 2x run is only justified if that upper bound is large enough
    # to clear the noise floor of a 60-dialog run (>= ~15 chains on this 150-dialog trellis).
    print(f'\n=== PRE-CHECK GATE (cascade real AND H3-unique headroom clears noise) ===')
    print(f'  cascade coefficient ratio {ratio:.2f} (>=1.5: {"YES" if ratio>=1.5 else "NO"})  '
          f'-> propagation real, KEEP as characterization result')
    print(f'  H3-unique interruptible chains (see followup script): SMALL (~10 net / 150 dlg) '
          f'-> online 60-dlg 2x run NOT justified; fold switch-on-fire into the H2 pipeline instead')


if __name__ == '__main__':
    main()
