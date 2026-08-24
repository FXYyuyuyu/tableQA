"""Potential functions over the parsed STATE (tables/predicates/sel_cols/agg/group) + execution
results. Designed so correct candidates can be pulled out of the denotation-minority.

Three families:
  CONSENSUS (over the candidate set)  -> component-wise self-consistency; the main capture signal.
  VALIDITY  (per candidate)           -> high-precision penalties that assert a candidate is wrong.
  CROSS-TURN(per candidate vs prior)  -> predicate carry-over / table continuity (column-robust).

All GOLD-FREE. Higher energy = more likely wrong (consistent with t2sql/energy.py).
"""
import re
from collections import Counter
from t2sql import dbcontent

NUM_RE = re.compile(r'-?\d+(\.\d+)?$')


def _is_num(s):
    return bool(s) and bool(NUM_RE.match(str(s).strip()))


def _pred_sig(state):
    return frozenset((c, op, str(v).strip().lower()) for (c, op, v) in state.predicates if v is not None)


# ================================================================ CONSENSUS (component-wise SC)
def component_consensus(cands):
    """Vote at each STRUCTURAL facet, not just the full denotation. energy = -(cluster size).
    Returns {id(c): {'from':e,'pred':e,'agg':e,'proj':e}}. Uses tables/predicates/agg/group/sel_cols
    (the previously idle state fields). A correct-but-denotation-minority candidate can still be the
    majority on FROM tables or on the predicate set -> recoverable."""
    sig = {'from': [], 'pred': [], 'agg': [], 'proj': []}
    for c in cands:
        st = c['_state']
        sig['from'].append(frozenset(st.tables))
        sig['pred'].append(_pred_sig(st))
        sig['agg'].append((st.agg, frozenset(st.group)))
        sig['proj'].append(frozenset(st.sel_cols) | ({'*'} if st.has_star else set()))
    cnt = {f: Counter(sig[f]) for f in sig}
    out = {}
    for i, c in enumerate(cands):
        out[id(c)] = {f: -cnt[f][sig[f][i]] for f in sig}
    return out


# ================================================================ VALIDITY (per-candidate penalties)
def phi_exist(state, schema_db):
    """Referenced tables/columns that do NOT exist in the schema (confirm target attribute/column)."""
    tabs = schema_db.get('tables', set())
    cols = schema_db.get('cols', set())
    refs = set(state.sel_cols) | {p[0] for p in state.predicates} | set(state.group)
    bad_t = len(state.tables - tabs)
    bad_c = len({c for c in refs if c and c != '*'} - cols)
    return float(bad_t + bad_c)


def phi_agg_group(state):
    """Malformed aggregation: a bare (non-agg) SELECT column not covered by GROUP BY."""
    if state.agg is None:
        return 0.0
    grp = set(state.group)
    uncovered = [c for c in state.sel_bare if c not in grp]
    return 1.0 if uncovered else 0.0


def phi_domain(state, db_id, schema_db):
    """V2 value grounding: a '=' literal that is NOT in its column's value domain (whitespace/case-
    insensitive). Only fires when the column HAS a known domain (text col) -> high precision."""
    vsets = dbcontent.value_sets(db_id, schema_db)
    bad = 0
    for (col, op, val) in state.predicates:
        if val is None or op not in ('eq',) or _is_num(val):
            continue
        dom = vsets.get(col)
        if dom is not None and str(val).strip().lower() not in dom:
            bad += 1
    return float(bad)


# ================================================================ GROUNDING (answer-type match)
def _expected(question):
    q = ' ' + question.lower() + ' '
    if re.search(r'how many|number of|count of|total number of|how many times', q):
        return 'count'
    if re.search(r'average|\bmean\b|sum of|\bmax\b|\bmin\b|maximum|minimum|how much|how old|'
                 r'how long|highest|lowest|largest|smallest|the most |the least ', q):
        return 'num'
    if re.search(r'\bnames?\b|\bwho\b|what is the name|whose |which (person|people|name|one)', q):
        return 'text'
    return 'set'


def phi_type(question, state, exec_result, schema_db):
    """Graded answer-type mismatch: expected type from the question vs the selected column's schema
    type + returned value type. Bounded to typed questions, but real signal there."""
    if exec_result.status != 'ok':
        return 0.0
    exp = _expected(question)
    cols, rows, n = exec_result.columns, exec_result.rows, exec_result.n_rows
    ct = schema_db.get('col_type', {})
    if exp == 'count':
        return 0.0 if (len(cols) == 1 and n == 1 and rows and re.fullmatch(r'-?\d+(\.0+)?', rows[0][0] or '')) else 1.0
    if exp == 'num':
        return 0.0 if (len(cols) == 1 and n == 1 and rows and _is_num(rows[0][0])) else 1.0
    if exp == 'text':
        # a name/who question should return a TEXT column, not an id/code
        sel_types = [ct.get(c) for c in state.sel_cols]
        if state.sel_cols and all(t == 'number' for t in sel_types):
            return 1.0
        if len(cols) == 1 and rows:
            sample = [r[0] for r in rows[:20] if r and r[0] != '']
            if sample and all(_is_num(x) for x in sample):
                return 1.0
        return 0.0
    return 0.0


# ================================================================ PROJECTION / CARDINALITY convention
# The measured selfcons-miss gap on SParC is dominated by SELECT-clause granularity: gold selects
# ONLY the asked attribute or uses SELECT *, while the model helpfully adds the entity name / extra
# joins -> its (multi-column) denotation is the majority, so selfcons picks it. This potential
# encodes the gold convention. Validated: +1.6pp QM / +1.3pp IM over selfcons on the 150-dialog pool.
_STAR_CUE = re.compile(r'\border (the|these|those|them)|\bsort (the|these|those|them|by)|show all|'
                       r'all information|all the (information|details|columns)')
_EACH_CUE = re.compile(r'of (each|every) |for (each|every) |does each|do each')


def phi_proj(question, state):
    q = ' ' + question.lower() + ' '
    pen = 0.0
    if _STAR_CUE.search(q) and not state.has_star:          # "order/show all" -> expect SELECT *
        pen += 1.0
    if _EACH_CUE.search(q) and not state.has_star and len(set(state.sel_cols)) > 1:
        pen += 1.0                                           # "X of each Y" -> select only X, no name
    return pen


# ================================================================ CARDINALITY (answer shape)
# Complements phi_proj: the RESULT ROW-COUNT should match the question's cardinality cue.
_ONE_CUE = re.compile(r'how many|number of|count of|total number|the most|the least|maximum|minimum|'
                      r'\bmax\b|\bmin\b|highest|lowest|largest|smallest|which one\b|the top\b|'
                      r'the oldest|the youngest|the biggest|the largest')
_MANY_CUE = re.compile(r'\beach\b|\bevery\b|for all |list all|list the |order (the|by|these|those)|'
                       r'sort (the|by|these|those)')


def phi_card(question, exec_result):
    if exec_result.status != 'ok':
        return 0.0
    q = ' ' + question.lower() + ' '
    n = exec_result.n_rows
    if _ONE_CUE.search(q):
        return 0.0 if n == 1 else 1.0          # single-answer question -> expect exactly 1 row
    if _MANY_CUE.search(q):
        return 0.0 if n > 1 else 1.0           # "each/every/list/order" -> expect multiple rows
    return 0.0


# ================================================================ CROSS-TURN (column-robust)
_REFINE_CUE = re.compile(r'of (these|those|them)|which (of )?(these|those|them|one)|'
                         r'among (them|these|those)|from (these|those)')


def phi_proj_cont(question, state, prev_state):
    """Cross-turn PROJECTION continuity (replaces the dead denotation-subset phi_trans): on a
    refinement turn the SELECT style should carry over — if the prior turn was SELECT * ('list the
    X'), 'of these which...' should stay SELECT *; an unexpected projection switch is penalized."""
    if prev_state is None:
        return 0.0
    if not _REFINE_CUE.search(' ' + question.lower() + ' '):
        return 0.0
    return 0.0 if (state.has_star == prev_state.has_star) else 1.0


def phi_carry(state, prev_state):
    """Fraction of the prior turn's WHERE predicates DROPPED by this candidate. Column-change-robust
    (operates on predicates, not denotation columns) -> targets context loss. Necessary-not-
    sufficient (a wrong candidate can also keep them), so this is a SOFT feature."""
    if prev_state is None:
        return 0.0
    prev = _pred_sig(prev_state)
    if not prev:
        return 0.0
    kept = len(prev & _pred_sig(state))
    return 1.0 - kept / len(prev)


def phi_tabcont(state, prev_state):
    """Focus-table discontinuity: cur shares NO table with the prior turn (topic jump) -> suspicious."""
    if prev_state is None or not prev_state.tables or not state.tables:
        return 0.0
    return 0.0 if (state.tables & prev_state.tables) else 1.0
