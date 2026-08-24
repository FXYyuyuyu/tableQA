"""Role-State (Rose-SQL component 1): a 10-dim binary structural blueprint of a SQL query.

roles = [selected, join, condition, order, group, union, except, intersect, in, nin]. Digitizes a
SQL into a comparable vector used for (a) blueprint-first reasoning and (b) the isomorphism check
that filters retrieved train transitions (component 2). Grounded: 42% of e005 fails have a Role-State
DIFF vs gold (join 19% / cond 12% / group 9% / in-nin 14%), the structural errors this targets."""
import sqlglot
from sqlglot import exp

ROLES = ['selected', 'join', 'condition', 'order', 'group',
         'union', 'except', 'intersect', 'in', 'nin']


def digitize(sql):
    """SQL -> {role: 0/1} dict (all 10 roles). Returns None if unparseable."""
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        a = None
    if a is None:
        return None
    v = {r: 0 for r in ROLES}
    if a.find(exp.Select):
        v['selected'] = 1
    if a.find(exp.Join):
        v['join'] = 1
    if a.find(exp.Where):
        v['condition'] = 1
    if a.find(exp.Order):
        v['order'] = 1
    if a.find(exp.Group):
        v['group'] = 1
    if a.find(exp.Union):
        v['union'] = 1
    if a.find(exp.Except):
        v['except'] = 1
    if a.find(exp.Intersect):
        v['intersect'] = 1
    for node in a.find_all(exp.In):
        if isinstance(node.parent, exp.Not):
            v['nin'] = 1
        else:
            v['in'] = 1
    return v


def vector(sql):
    d = digitize(sql)
    return tuple(d[r] for r in ROLES) if d is not None else None


def isomorphic(sql_a, sql_b):
    """Role-State isomorphism check (component 2): identical 10-dim structural signature."""
    va, vb = vector(sql_a), vector(sql_b)
    return va is not None and va == vb


def render(vec_dict):
    """Human-readable blueprint line for the prompt (active roles only)."""
    if not vec_dict:
        return '?'
    on = [r for r in ROLES if vec_dict.get(r)]
    return ', '.join(on) if on else '(none)'
