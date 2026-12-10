#!/usr/bin/env python3
"""e305 W9:反连接改写为 gold 惯用的 NOT IN(官方 EM 解析器解析不了 NOT EXISTS / LEFT JOIN … IS NULL,EM 必错)。
A  WHERE NOT EXISTS (SELECT … FROM B WHERE B.y = A.x [AND 其余只涉及 B 的条件]) → WHERE A.x NOT IN (SELECT B.y FROM B [WHERE 其余])
B  FROM A LEFT JOIN B ON A.x = B.y WHERE B.k IS NULL(B 的列在本层别处不用)→ FROM A WHERE A.x NOT IN (SELECT B.y FROM B)
改写后须能被官方解析器解析、且原库执行结果不变(子查询列含 NULL 时 NOT IN 不等价,由此拦下),否则返回 None。"""
import os, re, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'), os.path.join(REPO, 'src/experiments/e143_em_diagnosis')]
import sqlglot
from sqlglot import exp


def _fix_not(q):
    return re.sub(r'(?i)\bNOT\s+([\w\.]+)\s+(IN|LIKE)\b', r'\1 NOT \2', q)


def _conj(e):
    if isinstance(e, exp.And): return _conj(e.left) + _conj(e.right)
    if isinstance(e, exp.Paren) and isinstance(e.this, exp.And): return _conj(e.this)
    return [e]


def _and(xs):
    out = xs[0]
    for x in xs[1:]: out = exp.And(this=out, expression=x)
    return out


def _aliases(s):
    return {(t.alias_or_name or t.name).lower(): t.name.lower() for t in s.find_all(exp.Table) if t.find_ancestor(exp.Select) is s}


def _not_exists(a):
    changed = False
    for ex in list(a.find_all(exp.Exists)):
        par = ex.parent
        if not isinstance(par, exp.Not) or not isinstance(ex.this, exp.Select): continue
        sub, outer = ex.this, par.find_ancestor(exp.Select)
        if outer is None or not sub.args.get('where') or sub.args.get('group') or sub.args.get('joins'): continue
        oal, ial = _aliases(outer), _aliases(sub)
        is_outer = lambda c: bool(c.table) and c.table.lower() in oal and c.table.lower() not in ial
        is_inner = lambda c: (bool(c.table) and c.table.lower() in ial) or (not c.table and len(ial) == 1)
        conj = _conj(sub.args['where'].this)
        corr = [c for c in conj if isinstance(c, exp.EQ) and isinstance(c.left, exp.Column) and isinstance(c.right, exp.Column)
                and (is_outer(c.left) != is_outer(c.right)) and (is_inner(c.left) or is_inner(c.right))]
        if len(corr) != 1: continue
        rest = [c for c in conj if c is not corr[0]]
        if any(is_outer(col) for c in rest for col in c.find_all(exp.Column)): continue
        oc, ic = (corr[0].left, corr[0].right) if is_outer(corr[0].left) else (corr[0].right, corr[0].left)
        ns = sub.copy(); ns.set('expressions', [ic.copy()]); ns.set('distinct', None)
        ns.set('where', exp.Where(this=_and([r.copy() for r in rest])) if rest else None)
        par.replace(exp.Not(this=exp.In(this=oc.copy(), query=exp.Subquery(this=ns))))
        changed = True
    return changed


def _left_anti(a):
    changed = False
    for s in list(a.find_all(exp.Select)):
        js = s.args.get('joins') or []
        if len(js) != 1 or (js[0].args.get('side') or '').upper() != 'LEFT' or not s.args.get('where'): continue
        j = js[0]; b = j.this
        if not isinstance(b, exp.Table): continue
        on = j.args.get('on')
        if not isinstance(on, exp.EQ) or not isinstance(on.left, exp.Column) or not isinstance(on.right, exp.Column): continue
        bal = (b.alias_or_name or b.name).lower()
        bc = [c for c in (on.left, on.right) if (c.table or '').lower() == bal]
        ac = [c for c in (on.left, on.right) if (c.table or '').lower() != bal and c.table]
        if len(bc) != 1 or len(ac) != 1: continue
        conj = _conj(s.args['where'].this)
        isn = [c for c in conj if isinstance(c, exp.Is) and isinstance(c.this, exp.Column) and (c.this.table or '').lower() == bal and isinstance(c.expression, exp.Null)]
        if len(isn) != 1: continue
        rest = [c for c in conj if c is not isn[0]]
        used = [c for c in s.find_all(exp.Column) if (c.table or '').lower() == bal and c.find_ancestor(exp.Join) is None and not any(c is x or c in list(x.find_all(exp.Column)) for x in isn)]
        if used: continue
        sub = exp.Select(expressions=[exp.column(bc[0].name)]).from_(exp.Table(this=exp.to_identifier(b.name)))
        cond = exp.Not(this=exp.In(this=ac[0].copy(), query=exp.Subquery(this=sub)))
        s.set('joins', None)
        s.set('where', exp.Where(this=_and([r.copy() for r in rest] + [cond])))
        changed = True
    return changed


def antijoin(sql, db):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if not (_not_exists(a) | _left_anti(a)): return None
    out = _fix_not(a.sql(dialect='sqlite'))
    try:
        import normalize as _N
        if not _N.parses(out, db) or not _N.same_result(sql, out, db): return None
    except Exception: return None
    return out
