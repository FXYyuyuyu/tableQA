#!/usr/bin/env python3
"""e028a: ground the Query-Frame IR's two load-bearing hypotheses (zero API).

H-a COMPACTNESS AT SLOT LEVEL: errors should be 1-2 slot-family diffs for frame-diff repair demos
    to be compact. (e026a reported 41-47% single-family; here: full 1/2/3+ distribution.)
H-b SOURCE-TAG DISCRIMINATION: the frame's per-condition `source: stated|inherited|assumed` tag is
    only worth generating if "assumed" (no textual support in the dialogue) actually separates
    wrong-extra conditions from legitimate ones. Measure:
      * support rate of EXTRA predicates (present in pred, absent in gold) on error turns
      * support rate of predicates on CORRECT turns (base)
    Support = the predicate's value string (or column-name tokens) appears in the current question
    or any previous question of the dialogue. GATE: extra-predicate support rate <= base - 25pp.

Usage: PYTHONPATH=src:. .../python src/experiments/e028_query_frame/ground.py
"""
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e026_repair_ir'))

from mine import load_run, main_db_correct
from mine_operators import operators
from mtsql.state import sql_state as S

DEV_RUN = 'src/runs/e017_think_qwen'


def norm_tokens(s):
    return set(re.findall(r'[a-z0-9]+', str(s).lower()))


def supported(pred_tuple, dialog_text_tokens):
    """(col, op, val): value tokens or column-name tokens appear in the dialogue text."""
    col, _, val = pred_tuple
    vt = norm_tokens(val) if val is not None else set()
    ct = norm_tokens(col.replace('_', ' '))
    if vt and vt <= dialog_text_tokens:
        return True
    return bool(ct) and ct <= dialog_text_tokens


def main():
    rows = load_run(DEV_RUN)
    by_dlg = defaultdict(dict)
    for t, _ in rows:
        by_dlg[t['dialog_id']][t['turn_id']] = t

    # --- H-a: slot-family diff compactness on errors ---
    dist = Counter()
    for t, _ in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None or ok:
            continue
        prev = by_dlg[t['dialog_id']].get(t['turn_id'] - 1)
        ops, _ = operators(t['pred_sql'], t['gold'],
                           prev['gold'] if prev else None, prev['pred_sql'] if prev else None)
        fams = {o.split('(')[0].split('_')[0] for o in ops}   # PROJ/WHERE/AGG/TABLES/GROUP/ORDER/SETOP
        dist[min(len(fams), 3)] += 1
    n = sum(dist.values())
    print('=== H-a: slot-family diff size over dev errors ===')
    for k in sorted(dist):
        lbl = f'{k} famil{"y" if k==1 else "ies"}' + ('+' if k == 3 else '')
        print(f'  {lbl:12s}: {dist[k]:4d} ({100*dist[k]/n:.0f}%)')
    c12 = (dist[1] + dist[2]) / n
    print(f'  1-2 families: {100*c12:.0f}%   (compact-demo hypothesis wants >= 70%)')

    # --- H-b: source-tag discrimination ---
    extra_sup = extra_n = base_sup = base_n = 0
    for t, _ in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None:
            continue
        # dialogue text = all questions up to and including current
        txt = ' '.join(by_dlg[t['dialog_id']][j]['question']
                       for j in range(t['turn_id'] + 1) if j in by_dlg[t['dialog_id']])
        toks = norm_tokens(txt)
        sp = S.extract(t['pred_sql'])
        if not sp.parsed:
            continue
        if ok:
            for p in sp.predicates:
                base_n += 1
                base_sup += supported(p, toks)
        else:
            sg = S.extract(t['gold'])
            if not sg.parsed:
                continue
            gold_keys = {(p[0], str(p[2])) for p in sg.predicates}
            for p in sp.predicates:
                if (p[0], str(p[2])) in gold_keys:
                    continue                       # not extra: shared with gold
                extra_n += 1
                extra_sup += supported(p, toks)
    print('\n=== H-b: textual support of predicates (source-tag discrimination) ===')
    print(f'  CORRECT turns, all predicates : {base_sup}/{base_n} = {100*base_sup/max(base_n,1):.0f}% supported')
    print(f'  ERROR turns, EXTRA predicates : {extra_sup}/{extra_n} = {100*extra_sup/max(extra_n,1):.0f}% supported')
    gap = base_sup / max(base_n, 1) - extra_sup / max(extra_n, 1)
    print(f'  gap = {100*gap:.0f}pp   (gate: >= 25pp -> the `assumed` tag has discriminative teeth)')


if __name__ == '__main__':
    main()
