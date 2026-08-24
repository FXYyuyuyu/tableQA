"""SQLState: structural parse of a candidate SQL (sqlglot) + optional execution denotation.

Every trace row stores one of these — analysis (error taxonomy, projection audits, cross-turn
diffs) reads SQLStates instead of re-parsing SQL ad hoc, which is what kept scripts/ chaotic."""
from dataclasses import dataclass, field, asdict

import sqlglot
from sqlglot import exp

_CMP = (exp.EQ, exp.GT, exp.LT, exp.GTE, exp.LTE, exp.NEQ, exp.Like)


def _ast(sql):
    # SParC/CoSQL gold quotes string VALUES with double quotes; normalise so they parse as
    # literals, not identifiers (else phantom columns inflate every downstream diff)
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


@dataclass
class SQLState:
    parsed: bool = False
    tables: list = field(default_factory=list)        # FROM/JOIN tables (lowered, sorted)
    sel_cols: list = field(default_factory=list)      # selected column names
    sel_star: bool = False
    agg: str = ''                                     # first aggregate in SELECT (COUNT/...)
    predicates: list = field(default_factory=list)    # [(col, op, value_or_None)]
    group_by: list = field(default_factory=list)
    order_by: bool = False
    limit: bool = False
    set_op: str = ''                                  # union | intersect | except | ''

    def to_dict(self):
        return asdict(self)


def extract(sql):
    ast = _ast(sql)
    if ast is None:
        return SQLState(parsed=False)
    st = SQLState(parsed=True)
    st.tables = sorted({t.name.lower() for t in ast.find_all(exp.Table) if t.name})
    sel = ast.find(exp.Select)
    if sel is not None:
        for e in sel.expressions:
            if list(e.find_all(exp.Star)):
                st.sel_star = True
            st.sel_cols.extend(c.name.lower() for c in e.find_all(exp.Column) if c.name)
            a = e.find(exp.AggFunc)
            if a is not None and not st.agg:
                st.agg = a.key.upper()
    g = ast.find(exp.Group)
    if g is not None:
        st.group_by = [c.name.lower() for e in g.expressions for c in e.find_all(exp.Column) if c.name]
    st.order_by = ast.find(exp.Order) is not None
    st.limit = ast.find(exp.Limit) is not None
    for op_cls, name in ((exp.Union, 'union'), (exp.Intersect, 'intersect'), (exp.Except, 'except')):
        if isinstance(ast, op_cls):
            st.set_op = name
    for op in ast.find_all(*_CMP):
        col = op.find(exp.Column)
        lit = op.find(exp.Literal)
        if col is not None:
            st.predicates.append((col.name.lower(), op.key,
                                  str(lit.this) if lit is not None else None))
    return st
