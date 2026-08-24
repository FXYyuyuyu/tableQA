"""Deterministic value-literal normalization for selected SQL (post-selection repair).

Motivated by retro_analysis value_cases.jsonl: the selected SQL sometimes carries string-literal
convention defects that flip EX against the (unpadded) gold literal:
  - leading/trailing spaces inside a literal  ("' APG'", "'Aberdeen '")  -> trim
  - wrong case vs the DB value                ("'jetblue airways'")      -> case-snap to DB value
  - airport-code style casing                 ("'apg'" for a 3-letter code)-> uppercase

Only the *content of string literals* is ever rewritten; SQL structure is untouched, so the fix is
safe to apply to any selected candidate. Case/airport snapping only fire when a DB value confirms
the target form ("when safe"), so we never invent a value the DB does not contain.

IMPORTANT SParC nuance (see t2sql/dbcontent.py): DB text values are often space-PADDED ('APG ')
while gold literals are UNPADDED and EX matches gold. Therefore we TRIM toward the unpadded form and
never re-pad; case/airport snapping compares on stripped+lower and emits the stripped exact casing.
"""
import re

from t2sql import dbcontent

# quoted string literal: capture the inner text for either quote style
_LIT = {q: re.compile(q + r"([^" + q + r"]*)" + q) for q in ("'", '"')}
_AIRPORT_COL = re.compile(r"(airport|iata|icao|\bcode\b)", re.I)


def _db_forms(db_id, schema_db):
    """{stripped_lower -> stripped_exact_DB_casing}. Empty if the DB/schema is unavailable."""
    forms = {}
    try:
        vidx = dbcontent.value_index(db_id, schema_db)
    except Exception:
        return forms
    for vals in vidx.values():
        for v in vals:
            s = v.strip()
            if s:
                forms.setdefault(s.lower(), s)
    return forms


def trim_literals(sql):
    """Strip leading/trailing whitespace inside every string literal. Never empties a literal."""
    def fix(pat):
        def repl(m):
            inner = m.group(1)
            stripped = inner.strip()
            if stripped and stripped != inner:
                return m.group(0)[0] + stripped + m.group(0)[-1]
            return m.group(0)
        return repl
    for q, pat in _LIT.items():
        sql = pat.sub(fix(pat), sql)
    return sql


def case_snap(sql, db_id, schema_db):
    """Snap a literal to the DB's exact casing when it matches case-insensitively (stripped)."""
    forms = _db_forms(db_id, schema_db)
    if not forms:
        return sql
    for q, pat in _LIT.items():
        def repl(m):
            inner = m.group(1).strip()
            exact = forms.get(inner.lower())
            if exact and exact != m.group(1):
                return q + exact + q
            return m.group(0)
        sql = pat.sub(repl, sql)
    return sql


def airport_code_fix(sql, db_id, schema_db):
    """Uppercase airport/IATA-style 3-4 letter alpha literals when applicable.

    Fires only when (a) the literal is 3-4 ASCII letters, AND (b) either the compared column name
    looks like an airport/code column OR the uppercased form exists as a DB value -- so we never
    uppercase an ordinary short word by accident."""
    forms = _db_forms(db_id, schema_db)

    def apply(pat):
        def repl(m):
            inner = m.group(1).strip()
            if not re.fullmatch(r"[A-Za-z]{3,4}", inner):
                return m.group(0)
            up = inner.upper()
            if up == inner:
                return m.group(0)
            # context: column name on the other side of the comparison
            start = m.start()
            left = sql[max(0, start - 60):start]
            col_ctx = bool(_AIRPORT_COL.search(left))
            if col_ctx or up.lower() in forms:
                q = m.group(0)[0]
                return q + up + q
            return m.group(0)
        return repl
    for q, pat in _LIT.items():
        sql = pat.sub(apply(pat), sql)
    return sql


def value_literal_fix(sql, db_id=None, schema_db=None):
    """Compose the safe literal repairs. trim always runs; case/airport snap need a DB+schema."""
    if not sql:
        return sql
    out = trim_literals(sql)
    if db_id is not None and schema_db is not None:
        out = case_snap(out, db_id, schema_db)
        out = airport_code_fix(out, db_id, schema_db)
    return out
