import hashlib
import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
ROOT = OUT.parents[2]
ARCH = EXPS/'e392_history_factorial'
SETS = ('sparc', 'cosql')
ARMS = ('rewrite', 'local', 'masked')


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fold(db):
    return int(digest('e407|' + db)[:16], 16) % 5


def words(s):
    return ' '.join(re.findall(r'\w+', s.casefold()))


@lru_cache(None)
def tree(s):
    try:
        statements = sqlglot.parse(s, read='sqlite')
        if len(statements) == 1 and isinstance(statements[0], exp.Query):
            return statements[0]
    except (ValueError, sqlglot.errors.SqlglotError):
        pass


def render(n):
    return n.sql(dialect='sqlite', normalize=True)


def clauses(s):
    t = tree(s)
    if not isinstance(t, exp.Select):
        return {}
    out = {}
    for key, value in t.args.items():
        if value is None or value is False or value == []:
            continue
        family = 'projection' if key in ('expressions','distinct') else 'filter' if key == 'where' else 'other'
        nodes = value if isinstance(value,list) else [value]
        out.setdefault(family, {})[key] = tuple(render(n) if isinstance(n,exp.Expression) else str(n) for n in nodes)
    return out


def action(seed, new):
    a, b = clauses(seed), clauses(new)
    if not a or not b:
        return 'other'
    changed = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]
    if not changed:
        return 'keep'
    return changed[0] if len(changed) == 1 else 'other'


def db_connect(ds, db):
    path = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    return sqlite3.connect(f'file:{path}?mode=ro', uri=True)


@lru_cache(None)
def schema(ds, db):
    info = next(x for x in read(ROOT/'data'/ds/'tables.json') if x['db_id'] == db)
    tables = info['table_names_original']
    cols = info['column_names_original']
    lines = [t+'('+', '.join(c for j,c in cols if j == i)+')' for i,t in enumerate(tables)]
    fields = {f'{tables[j]}.{c}'.lower() for j,c in cols if j >= 0}
    return '\n'.join(lines), fields


def bound_field(sql, field):
    t = tree(sql)
    if t is None:
        return False
    table, col = field.casefold().split('.', 1)
    aliases = {n.alias_or_name.casefold(): n.name.casefold() for n in t.find_all(exp.Table)}
    return table in aliases.values() and any(n.name.casefold() == col and
        (not n.table or aliases.get(n.table.casefold(), n.table.casefold()) == table) for n in t.find_all(exp.Column))


def clause_has_field(sql, kind, col):
    t = tree(sql)
    if not isinstance(t,exp.Select):
        return False
    roots = t.expressions if kind == 'projection' else [t.args.get('where')]
    return any(n.name.casefold() == col for root in roots if root is not None for n in root.find_all(exp.Column))


def valid(ds, db, sql):
    import time
    from contextlib import closing
    if tree(sql) is None:
        return False
    with closing(db_connect(ds,db)) as con:
        deadline = time.monotonic()+8
        con.set_progress_handler(lambda: int(time.monotonic()>deadline), 5000)
        try:
            con.execute(sql).fetchone()
            return True
        except sqlite3.Error:
            return False
