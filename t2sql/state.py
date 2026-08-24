"""State σ_t: the executable dialogue state extracted from a candidate (parse + execution).

Carries both the EXECUTION-derived denotation (focus_rows F_t, result columns) used by the
cross-turn invariants, and the PARSE-derived structure (selected cols, predicates, agg) used by
grounding and the (later) transition operators.
"""
from dataclasses import dataclass, field
import sqlglot
from sqlglot import exp

_CMP = (exp.EQ, exp.GT, exp.LT, exp.GTE, exp.LTE, exp.NEQ, exp.Like)


def _ast(sql):
    # normalize SParC double-quoted string values so they don't parse as identifiers
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


@dataclass
class State:
    tables: set = field(default_factory=set)         # FROM/JOIN tables
    columns: list = field(default_factory=list)      # result columns (from execution)
    focus_rows: frozenset = frozenset()              # F_t (executed denotation)
    n_rows: int = 0
    sel_cols: list = field(default_factory=list)     # selected column names (parsed)
    sel_bare: list = field(default_factory=list)     # non-aggregated selected columns (for agg/group check)
    predicates: list = field(default_factory=list)   # [(col, op_key, value)]
    agg: str = None                                  # COUNT/SUM/AVG/MAX/MIN or None
    group: list = field(default_factory=list)        # GROUP BY column names
    has_star: bool = False


def extract(sql, exec_result):
    ast = _ast(sql)
    tables, sel, sel_bare, preds, agg, grp, star = set(), [], [], [], None, [], False
    if ast is not None:
        tables = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
        sel_node = ast.find(exp.Select)
        if sel_node is not None:
            for e in sel_node.expressions:
                if list(e.find_all(exp.Star)):
                    star = True
                cols = [c.name.lower() for c in e.find_all(exp.Column) if c.name]
                sel.extend(cols)
                if e.find(exp.AggFunc) is None:          # bare (non-aggregated) select item
                    sel_bare.extend(cols)
                a = e.find(exp.AggFunc)
                if a is not None and agg is None:
                    agg = a.key.upper()
        g = ast.find(exp.Group)
        if g is not None:
            for e in g.expressions:
                grp.extend(c.name.lower() for c in e.find_all(exp.Column) if c.name)
        for op in ast.find_all(*_CMP):
            col = op.find(exp.Column)
            lit = op.find(exp.Literal)
            if col is not None:
                preds.append((col.name.lower(), op.key, lit.this if lit is not None else None))
    return State(tables=tables, columns=exec_result.columns,
                 focus_rows=frozenset(exec_result.rows), n_rows=exec_result.n_rows,
                 sel_cols=sel, sel_bare=sel_bare, predicates=preds, agg=agg, group=grp, has_star=star)
