#!/usr/bin/env python3
"""
[NEW] Cross-turn EXECUTION consistency as an intent-independent error detector.

Premise (multi-turn only; single-turn methods structurally cannot do this):
adjacent turns in a SParC dialogue are usually refinements/aggregations/projections of the
previous turn, so their EXECUTION RESULTS must satisfy an algebraic relation -- checkable
WITHOUT gold:
  - count      ("how many ...")        -> result_t is a scalar == |result_{t-1}|
  - refine     ("of these, which ...") -> rows_t are a SUBSET of rows_{t-1}; and a refinement
                                          of a NON-EMPTY set returning 0 rows is suspicious
A violated relation = the turn-t SQL is (very likely) wrong, detected with no gold.

This prototype runs ENTIRELY on existing detailed.json (predicted SQL) + sqlite execution;
the only LLM-free signal. It reports coverage / precision / recall vs the ~16% LLM-judge ceiling,
and complementarity (errors this catches that the LLM judge missed).

Usage:
    python scripts/cross_turn_consistency.py
"""
import json
import os
import re
import sys
import sqlite3
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOG_DIR = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
DB_DIR = 'data/sparc/database'


# ---------------------------------------------------------------- execution
_exec_cache = {}


def execute_full(sql, db_id, cap=20000):
    """Run on the main DB, return (status, columns, rows). rows = list of str-tuples."""
    key = (db_id, sql)
    if key in _exec_cache:
        return _exec_cache[key]
    path = os.path.join(DB_DIR, db_id, db_id + '.sqlite')
    try:
        con = sqlite3.connect(path)
        con.text_factory = lambda b: b.decode(errors='ignore') if isinstance(b, bytes) else b
        cur = con.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchmany(cap)]
        con.close()
        out = ('ok', cols, rows)
    except Exception as e:
        try:
            con.close()
        except Exception:
            pass
        out = ('error', str(e), [])
    _exec_cache[key] = out
    return out


# ---------------------------------------------------------------- relation classifier (heuristic)
def has_backref(c):
    return bool(re.search(r'\b(these|those|them|the above|the ones?)\b', c))


def classify_relation(cur_q):
    """Only fire on cur questions that REFER BACK to the previous turn (these/those/them...).

    NOTE: surface heuristics on 'those/these' are POLYSEMOUS (subset vs projection vs union vs
    except). We conservatively route the non-subset senses to 'none' (skip) so the subset
    invariant only fires on genuine drill-downs. The principled fix is an LLM relation classifier.
    """
    c = ' ' + cur_q.lower().strip() + ' '
    if not has_backref(c):
        return 'none'                                   # topic switch -> no cross-turn relation
    # relaxation / union (cur is a SUPERSET, not an error) -> skip
    if re.search(r'\balso\b|as well|in addition|\btoo\b|what about|what other', c):
        return 'none'
    # projection to a RELATED entity ("cities in those countries") -> cur not a subset -> skip
    if re.search(r'\bin (those|these|them)\b|of (those|these|them) (countries|cities|people|'
                 r'students|cars|singers|orchestras)', c):
        return 'none'
    # exclusion / EXCEPT -> cur disjoint from prior
    if re.search(r'\bnot (one of |in )?(those|these|them)|other than (those|these|them)|'
                 r'except( for)? (those|these|them)|outside of (those|these|them)|that (are|do) not', c):
        return 'exclude'
    if re.search(r'how many|number of|count of|total number of', c):
        return 'count'                                  # invariant depends on cur agg fn (below)
    return 'refine'                                     # drill-down: cur subset of prior


AGG_RE = re.compile(r'\b(count|sum|avg|max|min)\s*\(', re.I)


def cur_agg(sql):
    m = AGG_RE.search(sql)
    return m.group(1).lower() if m else None


# ---------------------------------------------------------------- consistency check
def check(rel, prev, cur, cur_sql):
    """Return (checkable, violated, reason). Invariants chosen to be HIGH-PRECISION:
    only flag relations we can prove must hold regardless of intent."""
    ps, pcols, prows = prev
    cs, ccols, crows = cur

    if cs == 'error':
        return True, True, 'exec_error'                 # trivially wrong
    if ps == 'error' or len(prows) <= 1:
        return False, False, 'prior errored/scalar - not checkable'
    npp, npd = len(prows), len(set(prows))

    if rel == 'count':
        # only checkable when cur is a COUNT scalar (SUM/MAX/AVG have no size bound)
        if cur_agg(cur_sql) == 'count' and len(ccols) == 1 and len(crows) == 1:
            try:
                val = int(float(crows[0][0]))
            except Exception:
                return False, False, 'cur not numeric'
            # counting (a subset of) the prior set cannot EXCEED the prior size;
            # an over-count means the prior filter was dropped (cross-turn context loss)
            if val > max(npp, npd):
                return True, True, 'count_gt_prior'
            return True, False, 'count<=prior ok'
        return False, False, 'cur not a COUNT scalar'

    if rel == 'refine':
        if ccols == pcols and len(crows) > 0:           # same projection -> strict subset
            extra = len(set(crows) - set(prows))
            if extra > 0:
                return True, True, 'subset_violated'
            return True, False, 'subset holds'
        return False, False, 'refine but cols differ/empty'

    if rel == 'exclude':
        if ccols == pcols and len(crows) > 0:           # EXCEPT -> cur disjoint from prior
            inter = len(set(crows) & set(prows))
            if inter > 0:
                return True, True, 'exclude_overlap'
            return True, False, 'disjoint ok'
        return False, False, 'exclude but cols differ/empty'

    return False, False, 'no relation'


# ---------------------------------------------------------------- LLM-judge flags (for complementarity)
def load_llm_flags():
    flags = {}
    for f in os.listdir(LOG_DIR):
        if f.startswith('self_verify_results__') and f.endswith('.json'):
            for r in json.load(open(os.path.join(LOG_DIR, f), encoding='utf-8')):
                if r['is_ex_fail']:
                    flags.setdefault((r['dialog_id'], r['turn_id']), False)
                    flags[(r['dialog_id'], r['turn_id'])] |= r['flagged']   # union across judges
    return flags


# ---------------------------------------------------------------- main
def main():
    detailed = json.load(open(os.path.join(LOG_DIR, 'detailed.json'), encoding='utf-8'))
    errors = json.load(open(os.path.join(LOG_DIR, 'errors.json'), encoding='utf-8'))
    ex_fail = {(e['dialog_id'], e['turn_id']) for e in errors if e.get('ex_fail')}
    llm_flags = load_llm_flags()

    total_t1, checkable, flagged = 0, 0, 0
    tp, fp = 0, 0                       # flagged & ex_fail / flagged & ex_pass
    rel_counts = Counter()
    by_reason = {}                      # reason -> [tp, fp]  (per-invariant precision)
    flagged_examples = []
    # restricted view: only pairs whose PRIOR turn is EX-correct (trustworthy prior)
    r_flag = r_tp = r_fp = 0

    for did_str, dlg in detailed.items():
        did = int(did_str)
        db_id = dlg['db_id']
        turns = dlg['turns']
        for t in range(1, len(turns)):
            total_t1 += 1
            rel = classify_relation(turns[t]['utterance'])
            rel_counts[rel] += 1
            if rel == 'none':
                continue
            prev = execute_full(turns[t - 1]['pred'], db_id)
            cur = execute_full(turns[t]['pred'], db_id)
            ck, vio, reason = check(rel, prev, cur, turns[t]['pred'])
            if not ck:
                continue
            checkable += 1
            is_fail = (did, turns[t]['turn_id']) in ex_fail
            prior_ok = (did, turns[t - 1]['turn_id']) not in ex_fail
            if vio:
                flagged += 1
                tp += is_fail
                fp += (not is_fail)
                by_reason.setdefault(reason, [0, 0])
                by_reason[reason][0 if is_fail else 1] += 1
                if prior_ok:
                    r_flag += 1
                    r_tp += is_fail
                    r_fp += (not is_fail)
                if len(flagged_examples) < 14:
                    flagged_examples.append((did, turns[t]['turn_id'], db_id, rel, reason,
                                             is_fail, turns[t]['utterance'], turns[t]['pred']))

    n_exfail_t1 = sum(1 for (d, ti) in ex_fail if ti >= 1)

    def pct(a, b):
        return f'{100*a/b:.1f}%' if b else 'n/a'

    print(f'\nTurns with t>=1: {total_t1}')
    print(f'relation coverage: {rel_counts}')
    print(f'  checkable (relation + comparable results): {checkable}  ({pct(checkable, total_t1)})')
    print('\n=== cross-turn consistency as a detector (predicted prior) ===')
    print(f'  flagged: {flagged}   precision: {pct(tp, flagged)}  ({tp} true / {fp} false)')
    print(f'  recall over all EX-fail (t>=1, N={n_exfail_t1}): {pct(tp, n_exfail_t1)}')
    print(f'  >>> compare to LLM-judge recall ceiling ~16-18%')
    print('\n  precision PER INVARIANT (which rules are trustworthy):')
    for reason, (rtp, rfp) in sorted(by_reason.items(), key=lambda x: -(x[1][0] + x[1][1])):
        print(f'    {reason:<18} {rtp:2d} TP / {rfp:2d} FP   precision {pct(rtp, rtp + rfp)}')
    print('\n=== restricted to pairs with a CORRECT prior turn (signal ceiling) ===')
    print(f'  flagged: {r_flag}   precision: {pct(r_tp, r_flag)}  ({r_tp} true / {r_fp} false)')

    # complementarity: of the errors THIS flags, how many did the LLM judge miss?
    comp_total = comp_missed = 0
    for (did, tid, db_id, rel, reason, is_fail, q, pred) in flagged_examples:
        pass
    caught_keys = set()
    # recompute caught keys fully (not just examples)
    for did_str, dlg in detailed.items():
        did = int(did_str); db_id = dlg['db_id']; turns = dlg['turns']
        for t in range(1, len(turns)):
            rel = classify_relation(turns[t]['utterance'])
            if rel == 'none':
                continue
            ck, vio, _ = check(rel, execute_full(turns[t-1]['pred'], db_id),
                               execute_full(turns[t]['pred'], db_id), turns[t]['pred'])
            key = (did, turns[t]['turn_id'])
            if ck and vio and key in ex_fail:
                caught_keys.add(key)
    overlap = [k for k in caught_keys if k in llm_flags]
    llm_missed = [k for k in overlap if not llm_flags[k]]
    print('\n=== complementarity vs LLM judge (on overlap with judged samples) ===')
    print(f'  consistency-caught EX-fail also in LLM-judged set: {len(overlap)}')
    print(f'  of those, LLM judge MISSED: {len(llm_missed)}  ({pct(len(llm_missed), len(overlap))})')

    print('\n=== sample flags ===')
    for (did, tid, db_id, rel, reason, is_fail, q, pred) in flagged_examples:
        tag = 'TP' if is_fail else 'FP'
        print(f'  [{tag}] {did}-{tid} ({rel}) {db_id} :: {q}')
        print(f'        reason: {reason}')
        print(f'        pred: {pred[:120]}')

    out = os.path.join(LOG_DIR, 'cross_turn_consistency.json')
    json.dump({'total_t1': total_t1, 'checkable': checkable, 'flagged': flagged,
               'precision': (tp/flagged if flagged else None),
               'recall': (tp/n_exfail_t1 if n_exfail_t1 else None),
               'caught_keys': [list(k) for k in caught_keys]},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\nSaved -> {out}')


if __name__ == '__main__':
    main()
