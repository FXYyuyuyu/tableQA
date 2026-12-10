#!/usr/bin/env python3
"""e326 步骤 5:悬挂连表(连进来的表在 ON 之外不被引用、且只与一张表相连)。drop_dangling(sql) 删掉它及其 ON 条件(逐层 SELECT,迭代到不动点)。"""
import re
import sqlglot
from sqlglot import exp


def _names(t):
    return {(t.alias_or_name or '').lower(), (t.name or '').lower()} - {''}


def _drop_once(sel):
    frm = sel.args.get('from_') or sel.args.get('from'); joins = sel.args.get('joins') or []
    if not frm or not joins or not isinstance(frm.this, exp.Table): return False
    tabs = [frm.this] + [j.this for j in joins]
    if not all(isinstance(t, exp.Table) for t in tabs) or any(j.args.get('kind') or j.args.get('side') for j in joins): return False
    owner = lambda c: (c.table or '').lower()
    # 本层(不进子查询)ON 之外引用到的表别名;无前缀列视为可能引用任何表
    outside, unq = set(), False
    for c in sel.find_all(exp.Column):
        if c.find_ancestor(exp.Join) is not None: continue
        if c.find_ancestor(exp.Select) is not sel: continue
        if owner(c): outside.add(owner(c))
        else: unq = True
    if unq or sel.find(exp.Star) is not None and sel.find(exp.Star).find_ancestor(exp.Select) is sel and not isinstance(sel.find(exp.Star).parent, exp.Count): return False
    for k, t in enumerate(tabs):
        if _names(t) & outside: continue
        # 连接边:t 出现在哪些 ON 里、与谁相连
        nb = set(); my = _names(t)
        for j in joins:
            on = j.args.get('on')
            if on is None: return False
            cs = {owner(c) for c in on.find_all(exp.Column)}
            if cs & my: nb |= {x for x in cs if x not in my}
        if len(nb) != 1: continue
        if k == 0:
            # FROM 表悬挂:把第一个与它相连的 JOIN 表提升为 FROM
            j0 = next(j for j in joins if {owner(c) for c in j.args['on'].find_all(exp.Column)} & my)
            rest = [j for j in joins if j is not j0]
            if any({owner(c) for c in j.args['on'].find_all(exp.Column)} & my for j in rest): continue
            frm.set('this', j0.this); sel.set('joins', rest or None)
        else:
            j = joins[k - 1]
            if any({owner(c) for c in o.args['on'].find_all(exp.Column)} & my for o in joins if o is not j): continue
            sel.set('joins', [o for o in joins if o is not j] or None)
        return True
    return False


def drop_dangling(sql):
    if not sql or ' join ' not in ' ' + sql.lower().replace('\n', ' ') + ' ': return sql
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return sql
    ch = False
    for sel in list(a.find_all(exp.Select)):
        while _drop_once(sel): ch = True
    return a.sql(dialect='sqlite') if ch else sql


def has_dangling(sql): return drop_dangling(sql) != sql
