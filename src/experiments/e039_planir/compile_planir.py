#!/usr/bin/env python3
"""e039 Stage-0 (zero API): PlanIR compiler + error decomposition = the load-bearing test.

PlanIR (refined from samples; every slot COMPILABLE from a SQL, D also needs the prior turn's SQL):
  D  discourse/transition : scope {new|refine|reset} + inherited-predicate signature (multi-turn)
  R  result entity        : the core FROM entity (what the rows are)
  O  output               : kind {whole|attrs|quantity} + column-role set + distinct
  J  relations            : table set + schema-grounded join-edge set (over-join / wrong-join)
  A  aggregation          : agg fn + (count/sum/avg/max/min/none)
  G  grouping             : group-by role set + has-HAVING
  F  filters              : predicate (column-role, op) set  [values compared separately for D]
  K  order/top-k          : (has-order, direction, has-limit)   captures superlatives
  X  set/subquery         : set-op + has-subquery

Two load-bearing assumptions this measures on the 345 e017 dev errors:
  A1 PLAN-VISIBILITY: fraction of errors where compiled pred-PlanIR != gold-PlanIR (semantic, so
     PlanIR SUPERVISION has a target) vs == (surface/realization error PlanIR can't see).
  A2 COMPACTNESS: single-slot vs multi-slot diffs (like e026a) -> can PlanIR labels/demos be compact.
  + slot concentration, and the CONVENTION-vs-SEMANTIC split of the O slot (whole/named = the H2
    noise, separated from genuine column errors).

Usage: PYTHONPATH=src:. python src/experiments/e039_planir/compile_planir.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))

import sqlglot
from sqlglot import exp
from mine import load_run, main_db_correct

AGG = {'count': exp.Count, 'sum': exp.Sum, 'avg': exp.Avg, 'max': exp.Max, 'min': exp.Min}


def parse(sql):
    try:
        return sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return None


def _tables(ast):
    return frozenset(t.name.lower() for t in ast.find_all(exp.Table) if t.name)


def _amap(ast):
    m = {}
    for t in ast.find_all(exp.Table):
        if t.name:
            m[(t.alias or t.name).lower()] = t.name.lower()
    return m


def _col_role(c, amap):
    """column as table.col with alias resolved (schema-grounded role, alias-invariant)."""
    tab = amap.get((c.table or '').lower(), (c.table or '').lower())
    return f'{tab}.{(c.name or "").lower()}' if tab else (c.name or '').lower()


def _join_edges(ast, amap):
    edges = set()
    for eq in ast.find_all(exp.EQ):
        l, r = eq.left, eq.right
        if isinstance(l, exp.Column) and isinstance(r, exp.Column):
            a, b = _col_role(l, amap), _col_role(r, amap)
            if '.' in a and '.' in b and a.split('.')[0] != b.split('.')[0]:
                edges.add(frozenset((a, b)))
    return frozenset(edges)


def _preds(ast, amap):
    """WHERE comparison predicates as (col-role, op) and (col-role, op, value)."""
    sig, valued = set(), set()
    where = ast.find(exp.Where)
    if where is None:
        return frozenset(), frozenset()
    for cmp_t, op in [(exp.EQ, '='), (exp.NEQ, '!='), (exp.GT, '>'), (exp.LT, '<'),
                      (exp.GTE, '>='), (exp.LTE, '<='), (exp.Like, 'like')]:
        for node in where.find_all(cmp_t):
            l, r = node.left, node.right
            col = l if isinstance(l, exp.Column) else (r if isinstance(r, exp.Column) else None)
            lit = r if isinstance(r, exp.Literal) else (l if isinstance(l, exp.Literal) else None)
            if col is not None:
                cr = _col_role(col, amap)
                sig.add((cr, op))
                valued.add((cr, op, lit.this.strip().lower() if lit is not None else '?'))
    return frozenset(sig), frozenset(valued)


def compile_planir(sql, prev_sql=None):
    ast = parse(sql)
    if ast is None:
        return None
    amap = _amap(ast)
    sel = ast.find(exp.Select)
    tables = _tables(ast)
    # O
    star = bool(sel and any(isinstance(e, exp.Star) for e in sel.expressions))  # bare SELECT * only, not count(*)
    aggs = [a.key.lower() for a in ast.find_all(exp.AggFunc)]
    sel_cols = frozenset(_col_role(c, amap) for e in (sel.expressions if sel else [])
                         for c in e.find_all(exp.Column) if c.name)
    if aggs and len(sel.expressions) == 1:
        okind = 'quantity'
    elif star:
        okind = 'whole'
    else:
        okind = 'attrs'
    distinct = bool(sel and sel.args.get('distinct'))
    # J
    edges = _join_edges(ast, amap)
    # A
    a_fns = frozenset(aggs)
    # G
    group = sel.args.get('group') if sel else None
    g_by = frozenset(_col_role(c, amap) for e in (group.expressions if group else [])
                     for c in e.find_all(exp.Column) if c.name)
    having = bool(ast.find(exp.Having))
    # F
    psig, pval = _preds(ast, amap)
    # K
    order = sel.args.get('order') if sel else None
    direction = None
    if order:
        direction = 'desc' if any(o.args.get('desc') for o in order.expressions) else 'asc'
    limit = bool(sel and sel.args.get('limit'))
    # X
    setop = 'union' if ast.find(exp.Union) else ('intersect' if ast.find(exp.Intersect)
            else ('except' if ast.find(exp.Except) else 'none'))
    # subquery = a Select nested inside another Select
    n_selects = len(list(ast.find_all(exp.Select)))
    subq = n_selects > 1
    # D (needs prior)
    scope = 'new'
    inherited = False
    if prev_sql:
        pv = parse(prev_sql)
        if pv is not None:
            pv_tab = _tables(pv)
            pv_sig, _ = _preds(pv, _amap(pv))
            if tables & pv_tab:
                scope = 'refine'
                inherited = bool(psig & pv_sig)
    return {
        'D': (scope, inherited),
        'R': next(iter(sorted(tables)), None) if tables else None,   # crude core entity
        'O': (okind, sel_cols, distinct),
        'J': (tables, edges),
        'A': a_fns,
        'G': (g_by, having),
        'F': psig,
        'K': (direction, limit),
        'X': (setop, subq),
    }


def main():
    rows = load_run('src/runs/e017_think_qwen')
    by = defaultdict(dict)
    for t, _ in rows:
        by[t['dialog_id']][t['turn_id']] = t
    slot_diff = Counter()
    ndiff_slots = Counter()
    n_err = plan_visible = 0
    o_convention = o_semantic = 0
    examples = defaultdict(list)
    for t, _ in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None or ok:
            continue
        prev = by[t['dialog_id']].get(t['turn_id'] - 1)
        prev_gold = prev['gold'] if prev else None
        prev_pred = prev['pred_sql'] if prev else None
        pp = compile_planir(t['pred_sql'], prev_pred)
        gp = compile_planir(t['gold'], prev_gold)
        if pp is None or gp is None:
            continue
        n_err += 1
        diffs = [s for s in ['D', 'R', 'O', 'J', 'A', 'G', 'F', 'K', 'X'] if pp[s] != gp[s]]
        if diffs:
            plan_visible += 1
        ndiff_slots[min(len(diffs), 4)] += 1
        for s in diffs:
            slot_diff[s] += 1
            if len(examples[s]) < 2:
                examples[s].append((t['question'][:55], str(pp[s])[:50], str(gp[s])[:50]))
        # O convention vs semantic
        if 'O' in diffs:
            if pp['O'][0] != gp['O'][0] and pp['O'][1] == gp['O'][1]:
                o_convention += 1     # only the kind (whole/attrs) differs = convention
            else:
                o_semantic += 1       # columns differ = genuine

    print(f'e017 errors compiled: {n_err}\n')
    print(f'=== A1 PLAN-VISIBILITY (can PlanIR supervision even see the error?) ===')
    print(f'  pred-PlanIR != gold-PlanIR : {plan_visible}/{n_err} = {100*plan_visible/n_err:.0f}%  '
          f'(semantic, supervisable)')
    print(f'  pred-PlanIR == gold-PlanIR : {n_err-plan_visible}/{n_err} = '
          f'{100*(n_err-plan_visible)/n_err:.0f}%  (surface/realization — PlanIR too coarse)')
    print(f'\n=== A2 COMPACTNESS (slots that differ per error) ===')
    for k in sorted(ndiff_slots):
        lbl = f'{k} slots' + ('+' if k == 4 else '')
        print(f'  {lbl:9s}: {ndiff_slots[k]:4d} ({100*ndiff_slots[k]/n_err:.0f}%)')
    print(f'\n=== slot concentration (which slot carries the error) ===')
    for s, c in slot_diff.most_common():
        print(f'  {s}: {c:4d} ({100*c/n_err:.0f}% of errors)')
    print(f'\n=== O slot: convention-noise vs genuine ===')
    print(f'  convention-only (whole/attrs kind flip): {o_convention}')
    print(f'  genuine column error                   : {o_semantic}')
    for s in ['D', 'J', 'A', 'K', 'O']:
        print(f'\n--- {s} examples (pred vs gold) ---')
        for q, p, g in examples[s]:
            print(f'  [{q}]\n    pred {s}: {p}\n    gold {s}: {g}')


if __name__ == '__main__':
    main()
