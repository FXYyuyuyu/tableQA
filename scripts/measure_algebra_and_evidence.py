#!/usr/bin/env python3
"""
[NEW] Three measurements that ground the STT framework in data (not imagination):

(M1) TRANSITION ALGEBRA from data: execute consecutive GOLD SQL pairs, measure the actual
     denotation relation F_{t-1}->F_t. Answers "are the move types real / how complete?".
(M2) TYPE-GROUNDING headroom over pure execution filtering: how many EX-fail turns RUN FINE and
     return non-empty (so an execution filter passes them) yet mismatch gold in result shape/type.
(M3) BACKWARD-REVISION dialogue candidates: dialogues where an early originated error is shared by
     a later turn -> fixing the early turn would cascade-fix downstream (whole-dialogue evidence).

Usage: python scripts/measure_algebra_and_evidence.py
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.analyze_error_types as A
from scripts.cross_turn_consistency import execute_full

LOG = A.LOG_DIR


# ---------------------------------------------------------------- M1: gold transition relations
def relation(prev, cur):
    ps, pcols, prows = prev
    cs, ccols, crows = cur
    if ps == 'error' or cs == 'error':
        return 'exec_error'
    if len(ccols) == 1 and len(crows) == 1 and len(prows) > 1:
        return 'aggregate'                         # cur is a scalar over prior set
    if ccols != pcols:
        return 'projection/structural'             # different columns -> pivot/reshape
    sp, sc = set(prows), set(crows)
    if not sp and not sc:
        return 'both_empty'
    if sp == sc:
        return 'equal'
    if sc < sp:
        return 'subset(refine)'
    if sc > sp:
        return 'superset(relax)'
    if not (sp & sc):
        return 'disjoint(except)'
    return 'overlap'


def m1():
    det = json.load(open(os.path.join(LOG, 'detailed.json'), encoding='utf-8'))
    rels = Counter()
    n = 0
    for did, dlg in det.items():
        turns = dlg['turns']
        for t in range(1, len(turns)):
            n += 1
            prev = execute_full(turns[t - 1]['gold'], dlg['db_id'])
            cur = execute_full(turns[t]['gold'], dlg['db_id'])
            rels[relation(prev, cur)] += 1
    print('=== M1: GOLD transition relations (data-derived algebra) ===')
    print(f'consecutive gold pairs: {n}')
    # group into the 6 proposed move types + residual
    grp = {'REFINE': ['subset(refine)'], 'RELAX': ['superset(relax)'],
           'AGGREGATE': ['aggregate'], 'EXCEPT': ['disjoint(except)'],
           'PROJECT': ['projection/structural'], 'EQUAL(no-op)': ['equal'],
           'RESIDUAL': ['overlap', 'both_empty', 'exec_error']}
    covered = 0
    for name, keys in grp.items():
        c = sum(rels[k] for k in keys)
        if name != 'RESIDUAL':
            covered += c
        print(f'  {name:<16} {c:4d}  ({100*c/n:4.1f}%)   {[ (k,rels[k]) for k in keys if rels[k] ]}')
    print(f'  >>> covered by typed moves (incl EQUAL): {covered}/{n} = {100*covered/n:.1f}%; '
          f'RESIDUAL(overlap/empty/err) = {100*(n-covered)/n:.1f}%')


# ---------------------------------------------------------------- M2: type grounding vs exec filter
def m2():
    errs = [e for e in json.load(open(os.path.join(LOG, 'errors.json'), encoding='utf-8')) if e.get('ex_fail')]
    runs_ok_nonempty = arity_mismatch = 0
    for e in errs:
        ps, pcols, prows = execute_full(e['pred'], e['db_id'])
        gs, gcols, grows = execute_full(e['gold'], e['db_id'])
        if ps == 'ok' and len(prows) > 0:          # passes a pure execution filter
            runs_ok_nonempty += 1
            if gs == 'ok' and len(pcols) != len(gcols):
                arity_mismatch += 1                # wrong result SHAPE -> only type-grounding sees it
    n = len(errs)
    print('\n=== M2: type-grounding headroom OVER pure execution filtering ===')
    print(f'EX-fail total: {n}')
    print(f'  pass execution filter (run OK + non-empty) -> exec-filter BLIND to these: '
          f'{runs_ok_nonempty}  ({100*runs_ok_nonempty/n:.1f}%)')
    print(f'  of those, result ARITY != gold arity (shape/type mismatch type-grounding catches): '
          f'{arity_mismatch}  ({100*arity_mismatch/n:.1f}%)')
    print('  (arity is the CRUDEST type signal; value-type matching would catch more)')


# ---------------------------------------------------------------- M3: backward-revision candidates
def m3():
    det = json.load(open(os.path.join(LOG, 'detailed.json'), encoding='utf-8'))
    ex_fail = {(e['dialog_id'], e['turn_id']) for e in json.load(open(os.path.join(LOG, 'errors.json'), encoding='utf-8')) if e.get('ex_fail')}
    schema = A.build_schema()

    def wrong_set(pred, gold):
        pt, pc = A.elements(pred); gt, gc = A.elements(gold)
        if pt is None or gt is None: return None
        return (pt - gt) | (pc - gc)

    cand_dialogs = []
    for did_str, dlg in det.items():
        did = int(did_str); turns = dlg['turns']
        chain = []
        for t in range(1, len(turns)):
            tid = turns[t]['turn_id']
            if (did, tid) not in ex_fail: continue
            if (did, tid - 1) not in ex_fail: continue      # need a failing prior to revise
            wt = wrong_set(turns[t]['pred'], turns[t]['gold'])
            wp = wrong_set(turns[t - 1]['pred'], turns[t - 1]['gold'])
            if wt and wp and (wt & wp):
                chain.append((tid, sorted(wt & wp)))
        if chain:
            cand_dialogs.append((did, dlg['db_id'], chain))
    print('\n=== M3: backward-revision candidate dialogues (shared upstream error) ===')
    print(f'dialogues where fixing an upstream turn could cascade-fix a downstream turn: {len(cand_dialogs)}')
    print(f'total downstream turns that would benefit: {sum(len(c[2]) for c in cand_dialogs)}')
    for did, db, chain in cand_dialogs[:6]:
        print(f'  dialog {did} ({db}): downstream-shared-error turns {chain}')


if __name__ == '__main__':
    m1(); m2(); m3()
