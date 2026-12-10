"""e335:SQL 五成分(FROM 表集 / OUTPUT 投影 / WHERE 合取项 / GROUP+HAVING / ORDER+LIMIT)与动作标签(与 paradigms._demo_action 同口径)。"""
import sqlglot
from sqlglot import exp
from mtsql.gen.paradigms import _demo_action as action


def nrm(e):
    e = e.copy()
    for c in e.find_all(exp.Column): c.set('table', None)
    return e.sql(dialect='sqlite').lower()


_P = {}


def parts(sql):
    if sql in _P: return _P[sql]
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
        sel = a if isinstance(a, exp.Select) else (a.find(exp.Select) or a); w = sel.args.get('where')
        r = dict(FROM=frozenset(t.name.lower() for t in a.find_all(exp.Table)) | ({'#set'} if isinstance(a, (exp.Union, exp.Intersect, exp.Except)) else set()),
                 OUTPUT=frozenset(nrm(e) for e in sel.expressions),
                 WHERE=frozenset(nrm(c) for c in (w.this.flatten() if isinstance(w.this, exp.And) else [w.this])) if w else frozenset(),
                 GROUP=(nrm(sel.args['group']) if sel.args.get('group') else '') + '|' + (nrm(sel.args['having']) if sel.args.get('having') else ''),
                 ORDER=(nrm(sel.args['order']) if sel.args.get('order') else '') + '|' + (nrm(sel.args['limit']) if sel.args.get('limit') else ''))
    except Exception: r = None
    _P[sql] = r; return r
