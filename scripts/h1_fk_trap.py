#!/usr/bin/env python3
"""H1 grounding: the FK-MASQUERADE trap — pred treats an FK-like id column as a human-readable
attribute (SELECT/GROUP BY flights.Airline, which actually stores airlines.uid), instead of
joining the referenced table. GOLD-FREE detection; gold used only to SCORE the detector.

FK-like columns = declared FKs UNION value-inferred FKs (non-PK column whose distinct values are a
subset of another table's single-col PK values; catches Spider's undeclared FKs like
flights.Airline -> airlines.uid).

Detector (per pred, gold-free): pred SELECTs or GROUP-BYs a raw FK-like column c (T.c -> R.pk)
WITHOUT joining R, AND the question does not ask for an id/code/number. Suggested repair: join R,
project R's text-like name column.

Scored on ALL dev turns of the base CoE run: recall on EX-fail (esp. hard linking class),
false-fire on EX-pass. Zero API. Usage: python scripts/h1_fk_trap.py [--dataset sparc]
"""
import argparse, json, os, re, sqlite3, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sqlglot
from sqlglot import exp
from eval.exec_eval import eval_exec_match

RUN = 'deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
ID_TOKENS = re.compile(r'\b(id|ids|code|codes|number|numbers|uid|abbreviation)\b')

import importlib.util
_spec = importlib.util.spec_from_file_location(
    'aet', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analyze_error_types.py'))
aet = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(aet)


def infer_fk_like(db_path, tables_meta):
    """Return {(tab_lower, col_lower): ref_tab_lower}: declared FKs + value-inferred ones."""
    tabs = tables_meta['table_names_original']
    cols = tables_meta['column_names_original']
    types = tables_meta['column_types']
    pks = set(tables_meta['primary_keys'])
    out = {}
    for a, b in tables_meta.get('foreign_keys', []):
        out[(tabs[cols[a][0]].lower(), cols[a][1].lower())] = tabs[cols[b][0]].lower()
    if not os.path.exists(db_path):
        return out
    # single-column PKs per table: {tab_idx: (pk_col_name)}
    pk_by_tab = {}
    for pk in pks:
        ti = cols[pk][0]
        pk_by_tab.setdefault(ti, []).append(cols[pk][1])
    single_pk = {ti: v[0] for ti, v in pk_by_tab.items() if len(v) == 1}
    try:
        conn = sqlite3.connect(db_path); conn.text_factory = lambda x: str(x, 'utf-8', 'ignore')
        cur = conn.cursor()
        for j, (ti, cname) in enumerate(cols):
            if ti < 0 or j in pks or types[j] != 'number':
                continue
            key = (tabs[ti].lower(), cname.lower())
            if key in out:
                continue
            for rt, pkc in single_pk.items():
                if rt == ti:
                    continue
                try:
                    q = (f'SELECT COUNT(*) FROM (SELECT DISTINCT "{cname}" AS v FROM "{tabs[ti]}" '
                         f'WHERE v IS NOT NULL LIMIT 200) WHERE v NOT IN '
                         f'(SELECT "{pkc}" FROM "{tabs[rt]}")')
                    bad = cur.execute(q).fetchone()[0]
                    nv = cur.execute(f'SELECT COUNT(DISTINCT "{cname}") FROM "{tabs[ti]}"').fetchone()[0]
                    if bad == 0 and nv > 1:
                        out[key] = tabs[rt].lower()
                        break
                except Exception:
                    continue
        conn.close()
    except Exception:
        pass
    return out


def detect(pred, question, fk_like):
    """Gold-free: pred SELECTs/GROUP-BYs a raw FK-like column without joining the referenced table."""
    try:
        ast = sqlglot.parse_one(pred.replace('"', "'"), read='sqlite')
    except Exception:
        return False, None
    pred_tabs = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    exposed = set()                                   # columns surfaced to the user
    sel = ast.find(exp.Select)
    if sel is not None:
        for e in sel.expressions:
            if e.find(exp.AggFunc) is None:           # raw projected column (not inside count() etc.)
                exposed |= {c.name.lower() for c in e.find_all(exp.Column) if c.name}
    g = ast.find(exp.Group)
    if g is not None:
        exposed |= {c.name.lower() for c in g.find_all(exp.Column) if c.name}
    if ID_TOKENS.search(question.lower()):
        return False, None                            # user actually asked for ids/codes
    for (tab, col), ref in fk_like.items():
        if tab in pred_tabs and col in exposed and ref not in pred_tabs:
            return True, (tab, col, ref)
    return False, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='sparc')
    a = ap.parse_args()
    log_dir = os.path.join('log', a.dataset, RUN)
    detailed = json.load(open(os.path.join(log_dir, 'detailed.json'), encoding='utf-8'))
    tables = {d['db_id']: d for d in json.load(open(os.path.join('data', a.dataset, 'tables.json'),
                                                    encoding='utf-8'))}
    schema_v2 = aet.build_schema(os.path.join('data', a.dataset, 'tables.json'))
    db_root = os.path.join('data', a.dataset, 'database')

    fk_cache = {}
    n_fail = n_pass = 0
    fire_fail = fire_pass = 0
    fire_hard = hard_total = 0
    examples = []
    for did, dlg in detailed.items():
        db = dlg['db_id']
        if db not in fk_cache:
            fk_cache[db] = infer_fk_like(os.path.join(db_root, db, db + '.sqlite'), tables[db])
        for t in dlg['turns']:
            pred, gold = t['pred'], t['gold']
            db_path = os.path.join(db_root, db, db + '.sqlite')
            try:
                ok = eval_exec_match(db=db_path, p_str=pred, g_str=gold, plug_value=False,
                                     keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
            except Exception:
                ok = False
            fired, info = detect(pred, t['utterance'], fk_cache[db])
            if ok:
                n_pass += 1; fire_pass += fired
            else:
                n_fail += 1; fire_fail += fired
                c = aet.classify({'db_id': db, 'pred': pred, 'gold': gold}, schema_v2)
                if c['cat'] in ('schema_table', 'schema_col'):
                    hard_total += 1
                    if fired:
                        fire_hard += 1
                        if len(examples) < 5:
                            examples.append((t['utterance'], pred, gold, info))
    n_inferred = sum(len(v) for v in fk_cache.values())
    print(f'\ndataset={a.dataset}  FK-like columns found: {n_inferred} across {len(fk_cache)} dbs')
    print(f'turns: fail={n_fail} pass={n_pass}')
    prec = fire_fail / max(fire_fail + fire_pass, 1)
    base = n_fail / (n_fail + n_pass)
    print(f'\nFK-masquerade detector (gold-free):')
    print(f'  fires on EX-fail: {fire_fail}/{n_fail} ({100*fire_fail/n_fail:.0f}%)')
    print(f'  fires on EX-pass: {fire_pass}/{n_pass} ({100*fire_pass/n_pass:.0f}%)  <- false alarms')
    print(f'  precision {100*prec:.0f}%  (base rate {100*base:.0f}%, lift {prec/base:.2f})')
    print(f'  catches of HARD linking errors: {fire_hard}/{hard_total} ({100*fire_hard/max(hard_total,1):.0f}%)')
    print(f'\nexamples caught:')
    for q, p, g, info in examples:
        print(f'  Q: {q}\n    pred: {p[:100]}\n    gold: {g[:100]}\n    trap: {info}')


if __name__ == '__main__':
    main()
