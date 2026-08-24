"""DB content utilities shared by schema-enrichment (generation) and V2 value-snapping (candidates).

value_index : distinct values of low-cardinality TEXT columns -> for prompt hints + literal snapping.
enrich_block: a prompt block of representative column values (helps schema linking + exact casing).
snap_literals: replace a candidate's string literal with the EXACT DB value (fixes 'Jetblue'->'JetBlue').
"""
import os
import re
import sqlite3

DB_DIR = os.path.join('data', 'sparc', 'database')
_vidx_cache = {}
_lower_cache = {}


def value_index(db_id, schema_db, max_card=100, max_keep=20):
    """{(table, col): [values]} for TEXT columns with <= max_card distinct values."""
    if db_id in _vidx_cache:
        return _vidx_cache[db_id]
    path = os.path.join(DB_DIR, db_id, db_id + '.sqlite')
    out = {}
    try:
        con = sqlite3.connect(path)
        con.text_factory = lambda b: b.decode(errors='ignore') if isinstance(b, bytes) else b
        for tab, cols in schema_db['by_tab'].items():
            for col in cols:
                if schema_db['col_type'].get(col) != 'text':
                    continue
                try:
                    cur = con.execute(f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT {max_card + 1}')
                    vals = [str(r[0]) for r in cur.fetchall() if r[0] is not None and str(r[0]).strip()]
                except Exception:
                    vals = []
                if 0 < len(vals) <= max_card:
                    out[(tab, col)] = vals[:max_keep]
        con.close()
    except Exception:
        pass
    _vidx_cache[db_id] = out
    return out


def enrich_block(db_id, schema_db, max_cols=30, max_vals=8):
    """Prompt block: representative column values. Helps the model link question terms to the
    right column AND use the exact casing/spelling that lives in the DB."""
    vidx = value_index(db_id, schema_db)
    lines = []
    for (tab, col), vals in list(vidx.items())[:max_cols]:
        # show STRIPPED values: SParC DB values are space-padded (' APG'), and leaking that padding
        # into the prompt made the model copy it into literals -> mismatch the unpadded gold (-7-20pp).
        sample = ', '.join(repr(v.strip()) for v in vals[:max_vals])
        lines.append(f'  {tab}.{col}: {sample}')
    if not lines:
        return ''
    return ('Representative column values (use EXACT casing/spelling for filter literals):\n'
            + '\n'.join(lines))


def _norm(s):
    return s.strip().lower()                          # SParC DB values are space-padded ('APG ')


def _all_values_lower(db_id, schema_db):
    """{lower -> exact DB value}. CASE-only (NOT whitespace): SParC gold literals are UNPADDED while
    DB values are often padded ('APG '), and EX matches against gold — so snapping a clean literal to
    a padded DB value makes it DISagree with gold (returns data vs gold's empty). Only fix case (e.g.
    'Jetblue'->'JetBlue', where gold and DB agree); never add/strip padding."""
    if db_id in _lower_cache:
        return _lower_cache[db_id]
    allv = {}
    for vals in value_index(db_id, schema_db).values():
        for v in vals:
            allv.setdefault(v.lower(), v)
    _lower_cache[db_id] = allv
    return allv


def value_sets(db_id, schema_db):
    """{col_lower: set(normalized values)} for the value-domain (V2) potential; whitespace/case-insensitive."""
    out = {}
    for (tab, col), vals in value_index(db_id, schema_db).items():
        out.setdefault(col, set()).update(_norm(v) for v in vals)
    return out


def snap_literals(sql, db_id, schema_db):
    """Snap string literals to the exact DB value CASE (not whitespace). Fixes 'Jetblue'->'JetBlue'.
    Deliberately does NOT touch padding: SParC gold is unpadded and EX matches gold, so snapping to a
    padded DB value would break the match (see _all_values_lower)."""
    allv = _all_values_lower(db_id, schema_db)
    if not allv:
        return sql
    for quote in ("'", '"'):
        pat = re.compile(quote + r'([^' + quote + r']*)' + quote)

        def repl(m):
            exact = allv.get(m.group(1).lower())
            return f'{quote}{exact}{quote}' if exact and exact != m.group(1) else m.group(0)
        sql = pat.sub(repl, sql)
    return sql
