"""Executor: run a SQL on the main DB, return a structured result (deterministic evidence source).

Wraps sqlite directly so we get column names + rows (eval/exec_eval only returns rows). Results are
cached per (db, sql) since the trellis re-scores the same candidates many times.
"""
import os
import sqlite3
from dataclasses import dataclass, field

DB_DIR_DEFAULT = os.path.join('data', 'sparc', 'database')


@dataclass
class ExecResult:
    status: str                 # 'ok' | 'error'
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)     # list of str-tuples (NULL -> '')
    error: str = ''

    @property
    def n_rows(self):
        return len(self.rows)


_cache = {}


def run(sql, db_id, db_dir=DB_DIR_DEFAULT, cap=20000):
    key = (db_dir, db_id, sql)
    if key in _cache:
        return _cache[key]
    path = os.path.join(db_dir, db_id, db_id + '.sqlite')
    con = None
    try:
        con = sqlite3.connect(path)
        con.text_factory = lambda b: b.decode(errors='ignore') if isinstance(b, bytes) else b
        cur = con.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchmany(cap)]
        con.close()
        res = ExecResult('ok', cols, rows)
    except Exception as e:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
        res = ExecResult('error', [], [], str(e))
    _cache[key] = res
    return res
