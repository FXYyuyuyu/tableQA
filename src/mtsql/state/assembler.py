"""e008b BINDING assembler: realize the next SQL DETERMINISTICALLY from (previous committed SQL,
component-level edit deltas). On inherit-decision turns the model emits only the decision + edits;
THIS code produces the SQL — the state is the generative substrate, not explanation text.

Edit vocabulary (one per line under EDITS:, deliberately aligned with CoE-SQL's edit rules but
EXECUTED by code instead of rewritten by the model):
    select = <expr list> | * | COUNT(*)          replace the SELECT list
    where += <condition>                         AND-add a conjunct
    where -= <condition>                         remove a matching conjunct
    where ~= <old> -> <new>                      replace a conjunct
    group_by = <cols> | none
    having += <condition> | having = none
    order_by = <expr> [ASC|DESC] | none
    limit = <n> | none

Any parse/apply failure returns (None, reason) — the caller falls back to the model's own SQL
and traces assembled=false (the fallback RATE is itself a reported diagnostic)."""
import re

import sqlglot
from sqlglot import exp


def _parse(sql):
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


def _parse_cond(cond):
    try:
        node = sqlglot.parse_one(f'SELECT 1 WHERE {cond}', read='sqlite')
        w = node.find(exp.Where)
        return w.this if w is not None else None
    except Exception:
        return None


def _parse_select_list(items):
    try:
        node = sqlglot.parse_one(f'SELECT {items}', read='sqlite')
        return list(node.expressions) or None
    except Exception:
        return None


def _norm(node):
    return re.sub(r'\s+', ' ', node.sql(dialect='sqlite').lower()).strip()


def _conjuncts(where_node):
    if where_node is None:
        return []
    node = where_node.this if isinstance(where_node, exp.Where) else where_node
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        if isinstance(n, exp.And):
            stack.extend([n.this, n.expression])
        else:
            out.append(n)
    return out


def _rebuild_where(sel, conjs):
    if conjs:
        cond = conjs[0]
        for c in conjs[1:]:
            cond = exp.And(this=cond, expression=c)
        sel.set('where', exp.Where(this=cond))
    else:
        sel.set('where', None)
    return sel


def parse_edits(block):
    """EDITS block lines -> [(component, op, payload)]. Unknown lines -> None (caller falls back)."""
    ops = []
    for raw in (block or '').splitlines():
        line = raw.strip().lstrip('-').strip()
        if not line:
            continue
        m = re.match(r'(select|where|group_by|having|order_by|limit)\s*(\+=|-=|~=|=)\s*(.+)$',
                     line, re.I)
        if not m:
            return None
        ops.append((m.group(1).lower(), m.group(2), m.group(3).strip()))
    return ops


def assemble(prev_sql, ops):
    """Apply component edits to prev_sql. Returns (sql, None) or (None, reason)."""
    if not prev_sql or ops is None:
        return None, 'no prev sql or unparseable edits'
    ast = _parse(prev_sql)
    if ast is None:
        return None, 'prev sql unparseable'
    sel = ast if isinstance(ast, exp.Select) else ast.find(exp.Select)
    if sel is None or not isinstance(ast, exp.Select):
        return None, 'prev sql is not a plain SELECT (set-op/exotic)'  # keep binding conservative

    for comp, op, payload in ops:
        low = payload.lower().strip().rstrip(';')
        if comp == 'select' and op == '=':
            exprs = [exp.Star()] if low == '*' else _parse_select_list(payload)
            if not exprs:
                return None, f'bad select payload: {payload}'
            sel.set('expressions', exprs)
        elif comp == 'where':
            conjs = _conjuncts(sel.args.get('where'))
            if op == '+=':
                new = _parse_cond(payload)
                if new is None:
                    return None, f'bad condition: {payload}'
                conjs.append(new)
            elif op == '-=':
                tgt = _parse_cond(payload)
                if tgt is None:
                    return None, f'bad condition: {payload}'
                keep = [c for c in conjs if _norm(c) != _norm(tgt)]
                if len(keep) == len(conjs):
                    return None, f'condition to remove not found: {payload}'
                conjs = keep
            elif op == '~=':
                m = re.match(r'(.+?)\s*->\s*(.+)$', payload)
                if not m:
                    return None, f'bad replace syntax: {payload}'
                old, new = _parse_cond(m.group(1)), _parse_cond(m.group(2))
                if old is None or new is None:
                    return None, f'bad replace conditions: {payload}'
                hit = False
                for i, c in enumerate(conjs):
                    if _norm(c) == _norm(old):
                        conjs[i] = new; hit = True; break
                if not hit:
                    return None, f'condition to replace not found: {m.group(1)}'
            else:
                return None, f'bad where op {op}'
            _rebuild_where(sel, conjs)
        elif comp == 'group_by' and op == '=':
            if low == 'none':
                sel.set('group', None)
            else:
                cols = _parse_select_list(payload)
                if not cols:
                    return None, f'bad group_by: {payload}'
                sel.set('group', exp.Group(expressions=cols))
        elif comp == 'having':
            if op == '=' and low == 'none':
                sel.set('having', None)
            elif op in ('+=', '='):
                cond = _parse_cond(payload)
                if cond is None:
                    return None, f'bad having: {payload}'
                prev = sel.args.get('having')
                if op == '+=' and prev is not None:
                    cond = exp.And(this=prev.this, expression=cond)
                sel.set('having', exp.Having(this=cond))
            else:
                return None, f'bad having op {op}'
        elif comp == 'order_by' and op == '=':
            if low == 'none':
                sel.set('order', None)
            else:
                try:
                    node = sqlglot.parse_one(f'SELECT 1 ORDER BY {payload}', read='sqlite')
                    sel.set('order', node.find(exp.Order))
                except Exception:
                    return None, f'bad order_by: {payload}'
        elif comp == 'limit' and op == '=':
            if low == 'none':
                sel.set('limit', None)
            else:
                if not re.fullmatch(r'\d+', low):
                    return None, f'bad limit: {payload}'
                sel.set('limit', exp.Limit(expression=exp.Literal.number(low)))
        else:
            return None, f'unsupported edit {comp} {op}'
    try:
        return ast.sql(dialect='sqlite'), None
    except Exception as e:
        return None, f'render failed: {e}'
