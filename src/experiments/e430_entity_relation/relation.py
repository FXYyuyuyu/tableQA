"""Compile a previous single-table row set as a queryable relation."""
import re

from sqlglot import exp, parse_one, errors

NAME = 'previous_entities'
REFER = re.compile(r"\b(those|these|them|their|theirs|its|his|her|hers|him|they|it|ones|that|this)\b", re.I)


def parse(sql):
    try:
        return parse_one(sql, read='sqlite') if sql else None
    except errors.SqlglotError:
        return None


def entity_relation(sql, question, tables):
    if not REFER.search(question) or NAME in tables:
        return None
    q = parse(sql)
    if not isinstance(q, exp.Select) or not q.args.get('from_'):
        return None
    source = q.args['from_'].this
    if not isinstance(source, exp.Table) or source.name.lower() not in tables:
        return None
    if any(q.args.get(k) for k in ('joins','distinct','group','having','qualify','with_','windows')):
        return None
    if not q.args.get('where') and not (q.args.get('order') and q.args.get('limit')):
        return None
    if any(not isinstance(col, (exp.Column, exp.Star)) for col in q.expressions):
        return None
    order = q.args.get('order')
    if order and any(not isinstance(o.this, exp.Column) for o in order.expressions):
        return None
    if any(isinstance(n, (exp.AggFunc, exp.Window)) and n.find_ancestor(exp.Select) is q for n in q.walk()):
        return None
    return source.name, q.copy().select('*', append=False)


def compile_sql(sql, relation):
    if relation is None or NAME not in sql.lower():
        return sql, False
    q = parse(sql)
    if not isinstance(q, exp.Query) or any(c.alias_or_name.lower() == NAME for c in q.find_all(exp.CTE)):
        return '', False
    views = [t for t in q.find_all(exp.Table) if t.name.lower() == NAME]
    if not views:
        return sql, False
    for table in views:
        alias = table.args.get('alias')
        replacement = relation[1].copy().subquery()
        replacement.set('alias', alias.copy() if alias else exp.TableAlias(this=table.this.copy()))
        table.replace(replacement)
    return q.sql(dialect='sqlite'), True
