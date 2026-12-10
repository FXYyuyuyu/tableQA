"""Case-only literal repair grounded in the predicate's uniquely bound column.

The historical cross-column map remains available for archived replay only; e383
found that it could damage already correct literals. The default preserves exact
values, abstains on ambiguous bindings/matches, and never changes whitespace.
"""
import os
import re
import sqlite3

class _ValueMap(dict):
    def __init__(self, values, db_path):
        super().__init__(values)
        self.db_path = db_path

_MAP_CACHE = {}
NUM_RE = re.compile(r'-?\d+(\.\d+)?$')


def build_value_map(db_path, cap_per_col=3000):
    """{lower_value: exact_value} over all columns' distinct non-numeric string values."""
    if db_path in _MAP_CACHE:
        return _MAP_CACHE[db_path]
    out = _ValueMap({}, db_path)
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


def _legacy_snap_literals(sql, value_map):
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


def snap_literals(sql, value_map):
    """Repair case using the predicate's column; legacy mode is for archived replay only."""
    if os.environ.get('MTSQL_VALUE_SNAP_POLICY', 'scoped') == 'legacy':
        return _legacy_snap_literals(sql, value_map)
    path = getattr(value_map, 'db_path', None)
    if not path or not sql:
        return sql
    from mtsql.schema.scoped_values import snap_literals_scoped
    return snap_literals_scoped(sql, path)
