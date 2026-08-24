"""Deterministic sqlite execution — the only evidence source that ever showed 100% precision
(exec errors). Results cached per (db_path, sql); rows normalised to strings for stable hashing."""
import os
import sqlite3
from dataclasses import dataclass, field

ROW_CAP = 5000


@dataclass
class ExecResult:
    status: str = 'ok'                 # ok | error
    columns: list = field(default_factory=list)
    rows: tuple = ()                   # tuple of tuples of str
    n_rows: int = 0
    error: str = ''


_cache = {}


def run(sql, db_path):
    key = (db_path, sql)
    if key in _cache:
        return _cache[key]
    if not sql or not sql.strip():
        res = ExecResult(status='error', error='empty sql')
    elif not os.path.exists(db_path):
        res = ExecResult(status='error', error=f'db not found: {db_path}')
    else:
        try:
            conn = sqlite3.connect(db_path)
            conn.text_factory = lambda b: str(b, 'utf-8', 'ignore')
            cur = conn.cursor()
            cur.execute(sql)
            raw = cur.fetchmany(ROW_CAP)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = tuple(tuple(str(v) for v in r) for r in raw)
            conn.close()
            res = ExecResult(status='ok', columns=cols, rows=rows, n_rows=len(rows))
        except Exception as e:
            res = ExecResult(status='error', error=str(e)[:300])
    _cache[key] = res
    return res


def denotation_key(res):
    """Column-order-invariant denotation (None for exec errors) — matches EX semantics."""
    if res.status != 'ok':
        return None
    order = sorted(range(len(res.columns)), key=lambda i: res.columns[i].lower())
    return frozenset(tuple(r[i] for i in order) for r in res.rows)
