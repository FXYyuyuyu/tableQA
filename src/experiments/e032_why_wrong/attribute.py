#!/usr/bin/env python3
"""e032 (zero API): WHY can't the model fill the slot? Attribute each dev error to a root cause,
so Q2 (schema vs context vs other) is answered with counts, not intuition.

For each wrong turn, look at the pred->gold slot diff and classify the DOMINANT cause:

  SCHEMA_SIBLING   the wrong column/table is a "sibling" of the correct one: same column name on a
                   different table, OR a different column on a table already in the query whose name
                   is lexically close. => a schema-alignment / role-linker problem COULD help.
  CONTEXT_ELLIPSIS the current question is elliptical (short + backref/pronoun, no explicit entity)
                   and the error is in tables/projection that must be inherited. => de-context /
                   independent-semantics recovery COULD help.
  CONVENTION       projection */named, DISTINCT, count-vs-rows — benchmark convention, not a fact
                   about schema or context.
  VALUE            wrong literal value only.
  OTHER            none of the above (genuine reasoning error, aggregation logic, etc.)

A cause is only "fixable by method X" if it dominates. The split tells us whether M-Schema-style
schema methods (SCHEMA_SIBLING) or de-contextualization (CONTEXT_ELLIPSIS) have a real target.

Usage: PYTHONPATH=src:. .../python src/experiments/e032_why_wrong/attribute.py
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))

from mine import load_run, main_db_correct
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from mtsql.state import sql_state as S
from audit import load_schema

SCH = load_schema('sparc')
BACKREF = re.compile(r'\b(these|those|them|it|its|their|that|this|the ones?|the same|him|her|'
                     r'which|of (that|it|them)|among)\b')


def lexclose(a, b):
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    sa, sb = set(a.replace('_', ' ').split()), set(b.replace('_', ' ').split())
    return len(sa & sb) >= 1 and (a in b or b in a or len(sa & sb) / max(len(sa | sb), 1) >= 0.5)


def attribute(t, prev):
    db = t['db_id']
    sch = SCH.get(db, {})
    tab_cols = sch.get('tab_cols', {})
    sp, sg = S.extract(t['pred_sql']), S.extract(t['gold'])
    if not (sp.parsed and sg.parsed):
        return 'OTHER'
    q = t['question'].lower()

    pc = {c for c in sp.sel_cols} | {p[0] for p in sp.predicates}
    gc = {c for c in sg.sel_cols} | {p[0] for p in sg.predicates}
    wrong_cols = (pc - gc) | (gc - pc)
    pt, gt = set(sp.tables), set(sg.tables)
    wrong_tabs = pt ^ gt

    # SCHEMA_SIBLING: a wrong column is a sibling (same/near name on another table, or near-name
    # peer within a used table) of a right column
    sibling = False
    all_gold_items = gc | gt
    for wc in wrong_cols:
        for gcname in gc:
            if wc != gcname and lexclose(wc, gcname):
                sibling = True
        # same column name living on multiple tables in this db
        owners = [tt for tt, cols in tab_cols.items() if wc in cols]
        if len(owners) >= 2:
            sibling = True
    for wt in wrong_tabs:
        for gtn in gt:
            if wt != gtn and lexclose(wt, gtn):
                sibling = True

    # CONTEXT_ELLIPSIS: short elliptical question with backref, error is in table/projection scope
    elliptical = (len(q.split()) <= 8 and bool(BACKREF.search(' ' + q + ' ')))
    scope_err = bool(wrong_tabs) or (sp.sel_star != sg.sel_star)

    # CONVENTION
    conv = (sp.sel_star != sg.sel_star) or (bool(sp.agg) != bool(sg.agg) and 'how many' in q)

    # VALUE only
    pv = sorted(str(p[2]) for p in sp.predicates)
    gv = sorted(str(p[2]) for p in sg.predicates)
    val_only = (pc == gc and pt == gt and pv != gv and
                sorted(sp.sel_cols) == sorted(sg.sel_cols))

    # order: pure convention (star/count) first so multi-table-name bleed doesn't inflate SIBLING
    proj_only = (sp.sel_star != sg.sel_star and pt == gt and
                 sorted(p[0] for p in sp.predicates) == sorted(p[0] for p in sg.predicates))
    if proj_only or (conv and not (wrong_cols - {c for c in (pc^gc)})):
        if proj_only:
            return 'CONVENTION'
    if val_only:
        return 'VALUE'
    if elliptical and scope_err:
        return 'CONTEXT_ELLIPSIS'
    if sibling and wrong_cols:
        return 'SCHEMA_SIBLING'
    if conv:
        return 'CONVENTION'
    if wrong_tabs:
        return 'SCHEMA_SIBLING' if sibling else 'TABLE_OTHER'
    return 'OTHER'


def main():
    rows = load_run('src/runs/e017_think_qwen')
    by = defaultdict(dict)
    for t, _ in rows:
        by[t['dialog_id']][t['turn_id']] = t
    cnt = Counter()
    ex = defaultdict(list)
    nerr = 0
    for t, _ in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None or ok:
            continue
        nerr += 1
        prev = by[t['dialog_id']].get(t['turn_id'] - 1)
        c = attribute(t, prev)
        cnt[c] += 1
        if len(ex[c]) < 3:
            ex[c].append((t['db_id'], t['question'][:48], t['pred_sql'][:75], t['gold'][:75]))
    print(f'dev errors attributed: {nerr}\n')
    for c, k in cnt.most_common():
        print(f'  {c:18s} {k:4d}  ({100*k/nerr:.0f}%)')
    print()
    print('=> SCHEMA_SIBLING = schema-role-linker COULD target')
    print('   CONTEXT_ELLIPSIS = de-contextualization COULD target')
    print('   CONVENTION/VALUE/OTHER = neither schema nor context methods help')
    for c in ['SCHEMA_SIBLING', 'CONTEXT_ELLIPSIS', 'CONVENTION', 'OTHER']:
        print(f'\n--- {c} examples ---')
        for db, q, p, g in ex[c]:
            print(f'  [{db}] {q}\n    pred: {p}\n    gold: {g}')


if __name__ == '__main__':
    main()
