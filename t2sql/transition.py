"""Transition algebra (Layer 2). INVARIANT = definition (checked on denotations);
operator = implementation (re-applied during re-decode; stubbed for P1).

Move typing here is heuristic (P1); P2 replaces it with an LLM relation classifier. The invariant
is the deterministic, intent-independent part — it is what φ_trans scores.
"""
import re

MOVES = ['REFINE', 'RELAX', 'AGGREGATE', 'EXCEPT', 'PROJECT', 'EQUAL', 'OTHER']


def _backref(c):
    return bool(re.search(r'\b(these|those|them|the above|the ones?)\b', c))


def classify(cur_q):
    """Heuristic discourse-move typing from the current question (P1)."""
    c = ' ' + cur_q.lower().strip() + ' '
    if not _backref(c):
        return 'OTHER'
    if re.search(r'\balso\b|as well|in addition|\btoo\b|what about|what other', c):
        return 'OTHER'                                   # relaxation/union: weak check, skip
    if re.search(r'\bin (those|these|them)\b', c):
        return 'PROJECT'                                 # "X in those ..." -> related entity
    if re.search(r'\bnot (one of |in )?(those|these|them)|other than (those|these|them)|'
                 r'except( for)? (those|these|them)|outside of (those|these|them)|that (are|do) not', c):
        return 'EXCEPT'
    if re.search(r'how many|number of|count of|total number of', c):
        return 'AGGREGATE'
    return 'REFINE'


_AGG_RE = re.compile(r'\b(count|sum|avg|max|min)\s*\(', re.I)


def _cur_agg(sql):
    m = _AGG_RE.search(sql or '')
    return m.group(1).lower() if m else None


def invariant(move, prev, cur, cur_sql):
    """Definition of each move as a checkable predicate on denotations.
    Return (checkable, violated). High-precision invariants only."""
    if prev is None or cur is None:
        return False, False
    if cur.n_rows is None:
        return False, False
    pr, cr = prev.focus_rows, cur.focus_rows
    if len(pr) <= 1:                                      # prior scalar/empty -> not a comparable set
        return False, False

    if move == 'AGGREGATE':
        if _cur_agg(cur_sql) == 'count' and len(cur.columns) == 1 and cur.n_rows == 1:
            try:
                val = int(float(next(iter(cr))[0]))
            except Exception:
                return False, False
            return True, val > len(pr)                    # counting (a subset of) prior can't exceed it

        return False, False

    if move == 'REFINE':
        if cur.columns == prev.columns and cur.n_rows > 0:
            return True, not cr.issubset(pr)              # drill-down -> subset
        return False, False

    if move == 'EXCEPT':
        if cur.columns == prev.columns and cur.n_rows > 0:
            return True, len(cr & pr) > 0                 # complement -> disjoint
        return False, False

    if move == 'PROJECT':
        # NOTE: a cardinality key-alignment check was tried and ANTI-correlated (it penalizes
        # legitimate one-to-many projections like 'their flights'); dropped. Only the empty
        # collapse survives as a (weak) signal.
        if len(pr) > 0 and cur.n_rows == 0:
            return True, True                                 # non-empty entities -> empty: wrong
        return False, False

    return False, False                                  # RELAX/EQUAL/OTHER: no gating invariant in P1
