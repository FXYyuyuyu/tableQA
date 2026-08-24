#!/usr/bin/env python3
"""e027a: PATCH-SPACE ORACLE (zero API) — the load-bearing premise of the Repair-State proposal.

The user's plan: represent pred→gold as a minimal, executable AST patch with evidence + direction
+ protection; retrieve isomorphic repair transitions from the SAME model's train errors; have the
model produce/select the patch instead of regenerating SQL. Before building retrieval or selection,
measure the ceiling: WHAT FRACTION OF DEV ERRORS ARE REACHABLE BY ONE ENUMERABLE PATCH?
(e026c's full-regen ceiling was 9% — the patch route must beat that decisively.)

Patch vocabulary (all deterministic sqlglot edits; every patch touches ONE clause and protects the
rest by construction):
  DROP_PRED(i)        remove i-th WHERE conjunct
  PRED_COL_SWAP(i,c)  move a string-literal predicate to another column whose DB domain contains
                      the value (evidence-based enumeration, only columns of tables already in query)
  PROJ_STAR           SELECT * (keep FROM/WHERE/...)
  PROJ_PREV           splice previous turn's committed projection
  AGG_SWAP(j,fn)      replace j-th aggregate with COUNT/SUM/AVG/MAX/MIN
  DISTINCT_TOGGLE     add/remove SELECT DISTINCT
  ORDER_FLIP          toggle ASC/DESC on each ordered key
  ORDER_DROP, LIMIT_DROP, GROUP_DROP
(gap, documented: TABLE_DROP/ADD not in v1 — join surgery is not single-clause-safe.)

Outputs:
  * dev patch-space oracle: % of 345 dev errors with >=1 correct patch (official test-suite EX)
  * hit-type distribution dev vs train (transfer check, L1)
  * train Repair-State Transition corpus (evidence, patch, protection) -> transitions.jsonl (IR v2)

GATE: dev patch-oracle >= 25% of errors -> build e027b (retrieval + model-as-selector); else the
in-context repair program caps at regen's 9% and we record the boundary.

Usage: PYTHONPATH=src:. .../python src/experiments/e027_repair_state/patch_space.py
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
from t2sql import executor
from t2sql.genutil import ex_correct

DEV_RUN = 'src/runs/e017_think_qwen'
TRAIN_RUN = 'src/runs/e024_train_mining'
OUT_TRANS = 'src/experiments/e027_repair_state/transitions.jsonl'

AGGS = {'count': exp.Count, 'sum': exp.Sum, 'avg': exp.Avg, 'max': exp.Max, 'min': exp.Min}


def parse(sql):
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


def sql_of(ast):
    try:
        return ast.sql(dialect='sqlite')
    except Exception:
        return None


_dom_cache = {}

def per_col_domains(db_path):
    """{col_name_lower: set(lowered values)} (name-merged)."""
    if db_path in _dom_cache:
        return _dom_cache[db_path]
    import sqlite3
    dom = defaultdict(set)
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        cur = conn.cursor()
        for (tab,) in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            try:
                for col in [r[1] for r in cur.execute(f'PRAGMA table_info("{tab}")').fetchall()]:
                    for (v,) in cur.execute(f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT 2000').fetchall():
                        if isinstance(v, str):
                            dom[col.lower()].add(v.strip().lower())
            except Exception:
                continue
        conn.close()
    except Exception:
        pass
    _dom_cache[db_path] = dict(dom)
    return _dom_cache[db_path]


def conjuncts(where):
    c = where.this
    return list(c.flatten()) if isinstance(c, exp.And) else [c]


def enum_patches(pred_sql, prev_pred_sql, db_path):
    """Yield (patch_type, arg_desc, new_sql). Each patch = one clause edit, rest protected."""
    base = parse(pred_sql)
    if base is None:
        return
    sel0 = base.find(exp.Select)
    if sel0 is None:
        return

    def fresh():
        return parse(pred_sql)

    # DROP_PRED(i)
    w = sel0.args.get('where')
    if w is not None:
        cs = conjuncts(w)
        for i in range(len(cs)):
            ast = fresh(); s = ast.find(exp.Select); ww = s.args.get('where')
            cc = conjuncts(ww)
            rest = [c for j, c in enumerate(cc) if j != i]
            if rest:
                cond = rest[0]
                for r in rest[1:]:
                    cond = exp.And(this=cond, expression=r)
                ww.set('this', cond)
            else:
                s.set('where', None)
            ns = sql_of(ast)
            if ns:
                yield ('DROP_PRED', str(cs[i])[:40], ns)

        # PRED_COL_SWAP(i, c')
        dom = per_col_domains(db_path)
        for i, c in enumerate(cs):
            if not isinstance(c, (exp.EQ, exp.NEQ)):
                continue
            l, r = c.left, c.right
            col, lit = (l, r) if isinstance(l, exp.Column) else ((r, l) if isinstance(r, exp.Column) else (None, None))
            if col is None or not isinstance(lit, exp.Literal) or not lit.is_string:
                continue
            v = lit.this.strip().lower()
            cur_name = (col.name or '').lower()
            cands = [cn for cn, vals in dom.items() if cn != cur_name and v in vals][:3]
            for cn in cands:
                ast = fresh(); s = ast.find(exp.Select)
                cc = conjuncts(s.args['where'])
                tgt = cc[i]
                tcol = tgt.left if isinstance(tgt.left, exp.Column) else tgt.right
                tcol.set('this', exp.to_identifier(cn)); tcol.set('table', None)
                ns = sql_of(ast)
                if ns:
                    yield ('PRED_COL_SWAP', f'{cur_name}->{cn}', ns)

    # PROJ_STAR
    if not any(isinstance(e, exp.Star) for e in sel0.expressions):
        ast = fresh(); s = ast.find(exp.Select)
        s.set('expressions', [exp.Star()])
        ns = sql_of(ast)
        if ns:
            yield ('PROJ_STAR', '*', ns)

    # PROJ_PREV
    if prev_pred_sql:
        pv = parse(prev_pred_sql)
        psel = pv.find(exp.Select) if pv is not None else None
        if psel is not None:
            ast = fresh(); s = ast.find(exp.Select)
            new_exprs = []
            for e in psel.expressions:
                e2 = e.copy()
                for c in e2.find_all(exp.Column):
                    c.set('table', None)
                new_exprs.append(exp.Star() if list(e2.find_all(exp.Star)) else e2)
            s.set('expressions', new_exprs)
            ns = sql_of(ast)
            if ns and ns != pred_sql:
                yield ('PROJ_PREV', '', ns)

    # AGG_SWAP(j, fn)
    aggs = [n for n in sel0.find_all(exp.AggFunc)]
    for j, node in enumerate(aggs):
        cur = node.key.lower()
        for name, cls in AGGS.items():
            if name == cur:
                continue
            is_star = isinstance(node.this, exp.Star) or not node.args.get('this')
            if is_star and name != 'count':
                continue
            ast = fresh()
            targets = [n for n in ast.find(exp.Select).find_all(exp.AggFunc)]
            if j >= len(targets):
                continue
            t = targets[j]
            t.replace(cls(this=t.this.copy() if t.args.get('this') else exp.Star()))
            ns = sql_of(ast)
            if ns:
                yield ('AGG_SWAP', f'{cur}->{name}', ns)

    # DISTINCT_TOGGLE
    ast = fresh(); s = ast.find(exp.Select)
    if s.args.get('distinct'):
        s.set('distinct', None)
        lab = 'drop'
    else:
        s.set('distinct', exp.Distinct())
        lab = 'add'
    ns = sql_of(ast)
    if ns:
        yield ('DISTINCT_TOGGLE', lab, ns)

    # ORDER_FLIP / ORDER_DROP / LIMIT_DROP / GROUP_DROP
    if sel0.args.get('order'):
        ast = fresh(); s = ast.find(exp.Select)
        for o in s.args['order'].expressions:
            o.set('desc', not o.args.get('desc'))
        ns = sql_of(ast)
        if ns:
            yield ('ORDER_FLIP', '', ns)
        ast = fresh(); ast.find(exp.Select).set('order', None)
        ns = sql_of(ast)
        if ns:
            yield ('ORDER_DROP', '', ns)
    if sel0.args.get('limit'):
        ast = fresh(); ast.find(exp.Select).set('limit', None)
        ns = sql_of(ast)
        if ns:
            yield ('LIMIT_DROP', '', ns)
    if sel0.args.get('group'):
        ast = fresh(); ast.find(exp.Select).set('group', None)
        ns = sql_of(ast)
        if ns:
            yield ('GROUP_DROP', '', ns)


def deno(sql, db):
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return None
    o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)


def scan(run, label, use_testsuite):
    rows = load_run(run)
    by_dlg = defaultdict(dict)
    for t, _ in rows:
        by_dlg[t['dialog_id']][t['turn_id']] = t
    n_err = hits = 0
    hit_types = Counter()
    n_patches_all = []
    transitions = []
    for t, _ in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None or ok:
            continue
        n_err += 1
        db = t['db_id']
        db_path = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        prev = by_dlg[t['dialog_id']].get(t['turn_id'] - 1)
        gold_d = deno(t['gold'], db) if not use_testsuite else None
        found = None
        cnt = 0
        for ptype, arg, ns in enum_patches(t['pred_sql'], prev['pred_sql'] if prev else None, db_path):
            cnt += 1
            if found:
                continue
            if use_testsuite:
                good = ex_correct(ns, t['gold'], db)
            else:
                good = (deno(ns, db) is not None and deno(ns, db) == gold_d)
            if good:
                found = (ptype, arg, ns)
        n_patches_all.append(cnt)
        if found:
            hits += 1
            hit_types[found[0]] += 1
            ex0 = t.get('exec', {})
            transitions.append({
                'db': db, 'q': t['question'], 'turn_id': t['turn_id'],
                'wrong_sql': t['pred_sql'], 'patch': found[0], 'arg': found[1],
                'patched_sql': found[2],
                'evidence': {'exec_status': ex0.get('status'), 'n_rows': ex0.get('n_rows'),
                             'turn_pos': t['turn_id'], 'resp_len': len(t.get('response') or '')},
            })
    avg_p = sum(n_patches_all) / max(len(n_patches_all), 1)
    print(f'\n===== {label}: {n_err} errors =====')
    print(f'  avg enumerable patches/turn: {avg_p:.1f}')
    print(f'  PATCH-SPACE ORACLE: {hits}/{n_err} = {100*hits/n_err:.1f}% of errors reachable by ONE patch')
    print(f'  hit types: {dict(hit_types.most_common())}')
    return hit_types, hits, n_err, transitions


def main():
    dv_types, dv_hits, dv_n, _ = scan(DEV_RUN, 'DEV (e017, official test-suite)', use_testsuite=True)
    tr_types, tr_hits, tr_n, trans = scan(TRAIN_RUN, 'TRAIN (e024, main-db denotation)', use_testsuite=False)
    with open(OUT_TRANS, 'w', encoding='utf-8') as f:
        for tr in trans:
            f.write(json.dumps(tr, ensure_ascii=False) + '\n')
    print(f'\ntrain Repair-State Transitions saved: {len(trans)} -> {OUT_TRANS}')
    keys = set(dv_types) | set(tr_types)
    td, tt = sum(dv_types.values()) or 1, sum(tr_types.values()) or 1
    l1 = sum(abs(dv_types.get(k, 0) / td - tr_types.get(k, 0) / tt) for k in keys)
    print(f'hit-type distribution transfer train<->dev: L1 = {l1:.3f}')
    print(f'\nGATE dev patch-oracle >= 25%: {"PASS -> build e027b selector" if dv_hits/dv_n >= 0.25 else "FAIL -> in-context repair capped at regen 9%"}')
    print('(reference: e026c full-regen pair-oracle = 9% of fired-wrong)')


if __name__ == '__main__':
    main()
