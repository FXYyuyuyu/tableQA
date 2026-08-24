"""Evidence -> energy potentials. Each potential returns a NON-NEGATIVE energy
(0 = compatible/no problem, higher = more likely wrong). All GOLD-FREE.

  phi_valid  : execution validity (runs? non-empty?)            -- expected WEAK (M2: ~9% coverage)
  phi_ground : result type/shape vs the QUESTION's answer type  -- expected the WORKHORSE (M2: +50%)
  phi_trans  : cross-turn invariant violation                   -- multi-turn, lower coverage
  phi_schema : FK legality of joins                             -- expected WEAK (existence ~3%)
"""
import re
from t2sql import transition

NUM_RE = re.compile(r'-?\d+(\.\d+)?$')


def _is_num(s):
    return bool(s) and bool(NUM_RE.match(s.strip()))


# ----------------------------------------------------------------- phi_valid
def phi_valid(exec_result):
    if exec_result.status == 'error':
        return 1.0
    if exec_result.n_rows == 0:
        return 0.5                      # empty: weakly suspicious (legit-empty answers exist)
    return 0.0


# ----------------------------------------------------------------- phi_ground
def expected_answer(question):
    q = ' ' + question.lower() + ' '
    if re.search(r'how many|number of|count of|total number of|how many times', q):
        return 'count'
    if re.search(r'average|\bmean\b|sum of|\bmax\b|\bmin\b|maximum|minimum|how much|how old|'
                 r'how long|highest|lowest|largest|smallest|the most |the least ', q):
        return 'num'
    if re.search(r'\bnames?\b|\bwho\b|what is the name|whose |which (person|people|name|one)', q):
        return 'text'
    return 'set'


def phi_ground(question, exec_result):
    """Gold-free: does the result SHAPE/TYPE match what the question asks for?"""
    if exec_result.status != 'ok':
        return 0.0                       # avoid double-counting with phi_valid
    exp = expected_answer(question)
    cols, rows, n = exec_result.columns, exec_result.rows, exec_result.n_rows
    if exp == 'count':
        ok = len(cols) == 1 and n == 1 and rows and re.fullmatch(r'-?\d+(\.0+)?', rows[0][0] or '')
        return 0.0 if ok else 1.0
    if exp == 'num':
        ok = len(cols) == 1 and n == 1 and rows and _is_num(rows[0][0])
        return 0.0 if ok else 1.0
    if exp == 'text':
        # asked for a name but a single all-numeric column came back -> likely an id/code
        if len(cols) == 1 and rows:
            sample = [r[0] for r in rows[:20] if r and r[0] != '']
            if sample and all(_is_num(x) for x in sample):
                return 1.0
        return 0.0
    return 0.0


# ----------------------------------------------------------------- phi_trans
def phi_trans(move, prev_state, cur_state, cur_sql):
    checkable, violated = transition.invariant(move, prev_state, cur_state, cur_sql)
    return 1.0 if (checkable and violated) else 0.0


# ----------------------------------------------------------------- phi_schema
def phi_schema(state, schema_db):
    """FK legality: every join column-pair should be a declared FK or PK-anchored.
    Lightweight; existence/FK errors are ~3% so this is expected to be a weak separator."""
    pk = schema_db.get('pk', set())
    # we only have parsed predicates; treat '=' predicates between two columns as join conds is not
    # tracked here in P1 -> return 0 (placeholder). Kept for interface completeness.
    return 0.0
