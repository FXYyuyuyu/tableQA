#!/usr/bin/env python3
"""[NEW, zero-API] Value-grounding recovery on the SQL-schema-error turns.

Idea (from the make/maker cluster): when the question/SQL has a FILTER literal, the literal itself
locates the correct column -- 'amc hornet sporabout (sw)' lives in car_names.make, NOT .maker. So a
candidate that filters on a column whose value-domain does NOT contain its literal is value-ungrounded
-> wrong. This is a non-parametric signal orthogonal to the model's parametric guess.

For each turn: extract WHERE string literals from pred & gold; for each literal query the REAL sqlite
DB (trim+lower, to survive SParC padding) for which columns actually contain it; then report:
  * applicability : turns that have a filter literal at all
  * pred value-ungrounded : pred filters on a col that does NOT contain its literal (catchable error)
  * grounding -> gold : the literal DOES exist in gold's filter col (grounding points to the fix)

Usage: python scripts/test_value_grounding.py
"""
import os, re, sqlite3, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.analyze_error_types as A
from sqlglot import exp
from t2sql import schema as schema_mod
from scripts.test_indep_linking import schema_error_turns

DB_DIR = os.path.join('data', 'sparc', 'database')
NUM = re.compile(r'-?\d+(\.\d+)?$')


def where_lits(sql):
    """[(col_lower, val)] string equality/like predicates in WHERE."""
    ast = A._ast(sql)
    if ast is None:
        return []
    out = []
    w = ast.find(exp.Where)
    if not w:
        return []
    for pred in w.find_all((exp.EQ, exp.Like, exp.NEQ)):
        col = pred.find(exp.Column)
        lit = pred.find(exp.Literal)
        if col is not None and lit is not None and lit.is_string:
            v = str(lit.this).strip()
            if v and not NUM.match(v):
                out.append((col.name.lower(), v))
    return out


def cols_containing(db_id, sch, val, _cache={}):
    """Which text columns actually contain `val` (trim+lower)? Direct sqlite lookup."""
    key = (db_id, val.strip().lower())
    if key in _cache:
        return _cache[key]
    path = os.path.join(DB_DIR, db_id, db_id + '.sqlite')
    hits = set()
    try:
        con = sqlite3.connect(path)
        con.text_factory = lambda b: b.decode(errors='ignore') if isinstance(b, bytes) else b
        for tab, cols in sch['by_tab'].items():
            for c in cols:
                if sch['col_type'].get(c) != 'text':
                    continue
                try:
                    q = f'SELECT 1 FROM "{tab}" WHERE lower(trim("{c}"))=? LIMIT 1'
                    if con.execute(q, (val.strip().lower(),)).fetchone():
                        hits.add(c.lower())
                except Exception:
                    pass
        con.close()
    except Exception:
        pass
    _cache[key] = hits
    return hits


def main():
    SCH = schema_mod.load()
    turns = schema_error_turns()
    print(f'schema-linking error turns: {len(turns)}\n')

    applicable = pred_ungrounded = ground_to_gold = clean_fix = 0
    fixes = []
    for t in turns:
        sch = SCH[t['db_id']]
        pl = where_lits(t['pred']); gl = where_lits(t['gold'])
        if not (pl or gl):
            continue
        applicable += 1
        turn_ungrounded = turn_to_gold = False
        for pcol, pval in pl:
            hits = cols_containing(t['db_id'], sch, pval)
            if hits and pcol not in hits:                    # pred filters where the value ISN'T
                turn_ungrounded = True
                gold_cols = {c for c, _ in gl}
                if hits & gold_cols or hits & set(x.lower() for x in t['gc']):
                    turn_to_gold = True
        pred_ungrounded += turn_ungrounded
        ground_to_gold += turn_to_gold
        if turn_ungrounded and turn_to_gold:
            clean_fix += 1
            fixes.append((t['id'], t['q'][:50], [c for c, _ in pl], [c for c, _ in gl]))

    n = len(turns)
    print("=== value-grounding on SQL-schema-error turns ===")
    print(f"  turns with a filter literal (applicable) : {applicable}/{n}")
    if applicable:
        print(f"  pred is value-UNGROUNDED (filters where value isn't): {pred_ungrounded}/{applicable}")
        print(f"  grounding points to gold's filter col     : {ground_to_gold}/{applicable}")
        print(f"  CLEAN FIX (pred ungrounded + value in gold col): {clean_fix}/{applicable} "
              f"({100*clean_fix/applicable:.0f}% of applicable, {100*clean_fix/n:.0f}% of all schema errs)")
    print("\n  fixable turns:")
    for fid, q, pc, gc in fixes:
        print(f"    [{fid}] pred_filter={pc} gold_filter={gc}  Q: {q}")


if __name__ == '__main__':
    main()
