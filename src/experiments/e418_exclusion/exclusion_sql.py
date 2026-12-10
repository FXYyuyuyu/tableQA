"""Construct scoped alternatives for a top-level projected NOT IN query."""
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

COMPARISONS = (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE, exp.Like, exp.Between)


def parse_exclusion(sql):
    if not sql or 'not' not in sql.lower():
        return None
    try:
        root = parse_one(sql, read='sqlite')
    except (SqlglotError, ValueError):
        return None
    if not isinstance(root, exp.Select) or not root.args.get('where'):
        return None
    if any(root.args.get(k) for k in ('group','having','order','limit','offset','with','with_','qualify')):
        return None
    if not all(isinstance(p, exp.Column) for p in root.expressions):
        return None
    condition = root.args['where'].this
    parts = list(condition.flatten()) if isinstance(condition, exp.And) else [condition]
    exclusions = [p for p in parts if isinstance(p, exp.Not) and isinstance(p.this, exp.In)]
    if len(exclusions) != 1:
        return None
    anchor = exclusions[0]
    membership = anchor.this
    sub = membership.args.get('query')
    if not isinstance(membership.this, exp.Column) or not isinstance(sub, exp.Subquery):
        return None
    query = sub.this
    if not isinstance(query, exp.Select) or len(query.expressions) != 1:
        return None
    value = query.expressions[0]
    if not isinstance(value, exp.Column) or any(query.args.get(k) for k in ('limit','offset','group','having')):
        return None
    return root, parts, anchor, query


def has_value_filter(query):
    where = query.args.get('where')
    if not where:
        return False
    for node in where.walk():
        if isinstance(node, COMPARISONS) and node.find_ancestor(exp.Select) is query:
            operands = list(node.args.values())
            if any(isinstance(x, exp.Column) for x in operands) and any(isinstance(x, exp.Literal) for x in operands):
                return True
    return False


def difference_sql(parsed):
    root, parts, anchor, _ = parsed
    def branch(include):
        result = root.copy()
        clauses = [p.copy() for p in parts if p is not anchor]
        if include:
            clauses.append(anchor.this.copy())
        result.set('where', exp.Where(this=exp.and_(*clauses)) if clauses else None)
        return result
    return exp.Except(this=branch(False), expression=branch(True), distinct=True).sql(dialect='sqlite')


def variants(sql):
    parsed = parse_exclusion(sql)
    if not parsed:
        return {}
    root, _, anchor, query = parsed
    fixed = query.where(query.expressions[0].copy().is_(exp.Null()).not_())
    nullguard = root.copy()
    target = next(n for n in nullguard.walk() if n == anchor)
    target.this.args['query'].set('this', fixed)
    return dict(nullguard=nullguard.sql(dialect='sqlite'), difference=difference_sql(parsed))
