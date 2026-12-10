"""Gold-free, conservative entity-grain proposals; not equivalence rewrites."""
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(None)
def schema(db):
    path = ROOT / 'data/sparc/database' / db / f'{db}.sqlite'
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as con:
        out = {}
        for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            cols = list(con.execute('PRAGMA table_info("' + name.replace('"', '""') + '")'))
            out[name.lower()] = dict(name=name, cols={c[1].lower() for c in cols},
                                     pk=[c[1] for c in sorted(cols, key=lambda c: c[5]) if c[5]])
        return out


def words(text):
    # No semantic lexicon fitted to successes. Match schema nouns conservatively.
    return {w[:-3] + 'y' if w.endswith('ies') else w[:-1] if w.endswith('s') and not w.endswith('ss') else w
            for w in re.findall('[a-z]+', text.lower())}


def mentioned(table, question):
    ts = words(table) - {'table', 'data', 'info', 'information'}
    return bool(ts) and ts <= words(question)


def counted(table, question):
    noun = words(table)
    phrases = re.findall(r'\b(?:how many|number of)\s+((?:[a-z]+\s*){1,4})', question.lower())
    return any(noun <= words(' '.join(p.split()[:len(noun) + (p.startswith('distinct ') or p.startswith('unique '))]))
               for p in phrases)


def proposals(sql, db, question):
    if not sql:
        return {}
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        if not isinstance(tree, exp.Select) or tree.args.get('with') or tree.args.get('with_'):
            return {}
        if sum(1 for _ in tree.find_all(exp.Select)) != 1:
            return {}
        tables = list(tree.find_all(exp.Table))
        if not tables or any(t.name.lower() not in schema(db) for t in tables):
            return {}
        aliases = {t.alias_or_name.lower(): t for t in tables}
        if len(aliases) != len(tables):
            return {}

        def owner(col):
            if col.table:
                a = col.table.lower()
                return a if a in aliases and col.name.lower() in schema(db)[aliases[a].name.lower()]['cols'] else None
            matches = [a for a, t in aliases.items() if col.name.lower() in schema(db)[t.name.lower()]['cols']]
            return matches[0] if len(matches) == 1 else None

        def primary(a):
            return schema(db)[aliases[a].name.lower()]['pk']

        out = {}
        group = tree.args.get('group')
        if group and len(group.expressions) == 1 and isinstance(group.expressions[0], exp.Column):
            col = group.expressions[0]
            a = owner(col)
            if (a and primary(a) and col.name.lower() not in {p.lower() for p in primary(a)}
                    and mentioned(aliases[a].name, question)
                    and re.search(r'\b(each|every|which|most|least|highest|lowest)\b', question, re.I)):
                new = tree.copy()
                new.set('group', exp.Group(expressions=[exp.column(p, table=aliases[a].alias_or_name) for p in primary(a)]))
                out['key_group'] = dict(sql=new.sql(dialect='sqlite'), table=aliases[a].name,
                                         evidence=dict(group_column=col.sql(), primary_key=primary(a)))

        joins = tree.args.get('joins') or []
        if not joins or any(j.args.get('side') or j.args.get('method') or str(j.args.get('kind') or '').upper() not in ('', 'INNER') for j in joins):
            return out
        outside = list(tree.expressions) + [tree.args[k] for k in ('group', 'having', 'order') if tree.args.get(k)]
        if any(x.find(exp.Star) for x in tree.expressions if not isinstance(x, exp.Count)):
            # Aliased COUNT(*) is handled below without confusing SELECT *.
            if any(any(not isinstance(s.parent, exp.Count) for s in x.find_all(exp.Star)) for x in outside):
                return out
        if any(x.find(exp.Window) for x in outside):
            return out
        owners = {owner(c) for x in outside for c in x.find_all(exp.Column)}
        if None in owners or len(owners) > 1:
            return out
        if owners:
            a = next(iter(owners))
        else:
            candidates = [a for a, t in aliases.items() if counted(t.name, question)]
            if len(candidates) != 1:
                return out
            a = candidates[0]
        if not primary(a) or not mentioned(aliases[a].name, question):
            return out
        if any(c.find(exp.Star) for x in outside for c in x.find_all(exp.Count)):
            # Merely mentioning customers in "loans per customer" does not
            # make COUNT(*) a customer count. Require the counted noun itself.
            if not counted(aliases[a].name, question):
                return out
        keys = [exp.column(p, table=aliases[a].alias_or_name) for p in primary(a)]
        inner = tree.copy()
        inner.set('expressions', [k.copy() for k in keys])
        for key in ('group', 'having', 'order', 'limit', 'offset', 'distinct'):
            inner.set(key, None)
        new = tree.copy()
        from_key = 'from_' if 'from_' in tree.args else 'from'
        new.set(from_key, exp.From(this=aliases[a].copy()))
        new.set('joins', None)
        lhs = keys[0] if len(keys) == 1 else exp.Tuple(expressions=keys)
        new.set('where', exp.Where(this=exp.In(this=lhs, query=exp.Subquery(this=inner))))
        out['entity_semijoin'] = dict(sql=new.sql(dialect='sqlite'), table=aliases[a].name,
                                       evidence=dict(primary_key=primary(a), joins=len(joins)))
        return out
    except (sqlglot.errors.SqlglotError, sqlite3.Error, ValueError, KeyError):
        return {}
