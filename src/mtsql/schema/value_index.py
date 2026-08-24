"""Deterministic value snapping (e003 backstop): fix a predicted string literal's CASE to the exact
DB value ('Jetblue Airways' -> 'JetBlue Airways'). The one repair with 100% precision in the audit.

Case-only, never padding: the lower->exact map keys preserve trailing spaces, so a clean literal
'apg' never matches a padded DB value 'APG ' (lower 'apg ') — snapping padding would DISagree with
the unpadded SParC gold and break EX. Ported faithfully from the legacy dbcontent.snap_literals.
"""
import os
import re
import sqlite3

_MAP_CACHE = {}
NUM_RE = re.compile(r'-?\d+(\.\d+)?$')


def build_value_map(db_path, cap_per_col=3000):
    """{lower_value: exact_value} over all columns' distinct non-numeric string values."""
    if db_path in _MAP_CACHE:
        return _MAP_CACHE[db_path]
    out = {}
    if not os.path.exists(db_path):
        _MAP_CACHE[db_path] = out
        return out
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        cur = conn.cursor()
        tabs = [r[0] for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tab in tabs:
            try:
                cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{tab}")').fetchall()]
            except Exception:
                continue
            for col in cols:
                try:
                    rows = cur.execute(
                        f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT {cap_per_col}').fetchall()
                except Exception:
                    continue
                for (v,) in rows:
                    if isinstance(v, str) and v and not NUM_RE.match(v.strip()):
                        out.setdefault(v.lower(), v)
        conn.close()
    except Exception:
        pass
    _MAP_CACHE[db_path] = out
    return out


def snap_literals(sql, value_map):
    """Replace a string literal with the case-canonical DB value when only the case differs."""
    if not value_map or not sql:
        return sql
    for quote in ("'", '"'):
        pat = re.compile(quote + r'([^' + quote + r']*)' + quote)

        def repl(m):
            exact = value_map.get(m.group(1).lower())
            return f'{quote}{exact}{quote}' if exact and exact != m.group(1) else m.group(0)
        sql = pat.sub(repl, sql)
    return sql
