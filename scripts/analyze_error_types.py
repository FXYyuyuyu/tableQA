#!/usr/bin/env python3
"""
Decompose the EX-fail turns by WHAT diverges between pred and gold, to locate the headroom.

v2 taxonomy (fixes the v1 flaw that SELECT-projection diffs inflated "schema-linking"):
  - parse_fail        sqlglot cannot parse pred or gold.
  - schema_table      BODY (FROM/WHERE/GROUP/ORDER, incl. subqueries) uses different TABLES.
  - schema_col        body tables equal but body COLUMNS differ.
      both carry:  existence (uses a nonexistent element -> V1 territory)
                   fk_link   (pred-extra table is FK-adjacent to a gold table -> naming-trap hint, B)
                   sibling   (pred-extra col co-resides in a table with a missing gold col -> B)
  - projection_only   body IDENTICAL, only the outer SELECT list differs (* vs cols / col choice).
                      EX-metric artifact of annotation convention, NOT a linking failure.
  - value_only        same body+projection, STRING literal values differ (case-SENSITIVE compare;
                      case_only flagged separately). -> V2 value grounding.
  - logic_other       agg/op/group/order/join-cond/setop/limit/numeric-literal.
Every sample also gets:
  - inherited         turn>0 AND the previous turn of the same dialog also EX-failed (cascade, C)
  - shared_prev       inherited AND current pred shares a wrong element with the previous pred.

Also cross-references self-verify runs (if present) for detection recall per category.

Usage:
    python scripts/analyze_error_types.py [--dataset sparc|cosql] [--log_dir PATH]
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sqlglot
from sqlglot import exp

RUN_NAME = 'deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'


# ---------------------------------------------------------------- schema
def build_schema(tables_path):
    """{db_id: {'tables', 'cols', 'by_tab', 'fk_edges'}} all lowercased.
    fk_edges = set of frozenset({tab_a, tab_b}) declared FK-adjacent."""
    with open(tables_path, encoding='utf-8') as f:
        dbs = json.load(f)
    schema = {}
    for db in dbs:
        tabs = [t.lower() for t in db['table_names_original']]
        cols = db['column_names_original']
        by_tab = {t: set() for t in tabs}
        for (ti, cname) in cols:
            if ti >= 0:
                by_tab[tabs[ti]].add(cname.lower())
        allcols = set().union(*by_tab.values()) if by_tab else set()
        fk_edges = set()
        for (a, b) in db.get('foreign_keys', []):
            ta, tb = tabs[cols[a][0]], tabs[cols[b][0]]
            if ta != tb:
                fk_edges.add(frozenset((ta, tb)))
        schema[db['db_id']] = {'tables': set(tabs), 'cols': allcols, 'by_tab': by_tab,
                               'fk_edges': fk_edges}
    return schema


# ---------------------------------------------------------------- sql element extraction
def _ast(sql):
    # SParC/CoSQL gold quotes STRING VALUES with double quotes ("JetBlue"), which sqlglot would
    # read as identifiers -> phantom columns. Normalize to single quotes.
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


def _is_outer_select(sel):
    """True for a top-level SELECT (root, or a set-op branch): its projection is the OUTER
    projection. Selects under WHERE/IN/EXISTS/HAVING/FROM-subquery are BODY semantics."""
    p = sel.parent
    while p is not None:
        if not isinstance(p, (exp.Union,)):        # Union covers INTERSECT/EXCEPT subclasses
            return False
        p = p.parent
    return True


def split_elements(sql):
    """Return (body_tables, body_cols, sel_cols, sel_star) with outer SELECT list separated out.
    body = everything except the outer projection (incl. subquery internals)."""
    ast = _ast(sql)
    if ast is None:
        return None
    outer_col_nodes, sel_cols, sel_star = set(), set(), False
    for sel in ast.find_all(exp.Select):
        if _is_outer_select(sel):
            for e in sel.expressions:
                if list(e.find_all(exp.Star)):
                    sel_star = True
                for c in e.find_all(exp.Column):
                    if c.name and c.name != '*':
                        sel_cols.add(c.name.lower())
                        outer_col_nodes.add(id(c))
    tables = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    body_cols = {c.name.lower() for c in ast.find_all(exp.Column)
                 if c.name and c.name != '*' and id(c) not in outer_col_nodes}
    return {'tables': tables, 'body_cols': body_cols, 'sel_cols': sel_cols, 'star': sel_star}


def literals(sql, strings_only=True):
    """STRING literal values, case-SENSITIVE (case errors DO fail EX)."""
    ast = _ast(sql)
    if ast is None:
        return set()
    if strings_only:
        return {str(l.this) for l in ast.find_all(exp.Literal) if l.is_string}
    return {str(l.this) for l in ast.find_all(exp.Literal)}


# ---------------------------------------------------------------- classify one error
def classify(rec, schema):
    db = schema.get(rec['db_id'], {'tables': set(), 'cols': set(), 'by_tab': {}, 'fk_edges': set()})
    p, g = split_elements(rec['pred']), split_elements(rec['gold'])
    if p is None or g is None:
        return {'cat': 'parse_fail', 'semantic': False, 'extra_tabs': [], 'extra_cols': [],
                'nonexistent': [], 'fk_link': False, 'sibling': False, 'case_only': False}

    extra_tabs, missing_tabs = p['tables'] - g['tables'], g['tables'] - p['tables']
    extra_body, missing_body = p['body_cols'] - g['body_cols'], g['body_cols'] - p['body_cols']
    nonexistent = (p['tables'] - db['tables']) | ((p['body_cols'] | p['sel_cols']) - db['cols'])
    proj_diff = (p['sel_cols'] != g['sel_cols']) or (p['star'] != g['star'])

    fk_link = any(frozenset((et, gt)) in db['fk_edges'] for et in extra_tabs for gt in g['tables'])
    sibling = any(ec in cols and mc in cols for cols in db['by_tab'].values()
                  for ec in extra_body for mc in missing_body)

    plits, glits = literals(rec['pred']), literals(rec['gold'])
    case_only = (plits != glits and
                 {s.lower() for s in plits} == {s.lower() for s in glits})

    if extra_tabs or missing_tabs:
        cat, semantic = 'schema_table', len(nonexistent) == 0
    elif extra_body or missing_body:
        cat, semantic = 'schema_col', len(nonexistent) == 0
    elif proj_diff:
        cat, semantic = 'projection_only', True      # body identical -> convention, not linking
    elif plits != glits:
        cat, semantic = 'value_only', False
    else:
        cat, semantic = 'logic_other', False
    return {'cat': cat, 'semantic': semantic,
            'extra_tabs': sorted(extra_tabs), 'extra_cols': sorted(extra_body),
            'nonexistent': sorted(nonexistent), 'fk_link': fk_link, 'sibling': sibling,
            'case_only': case_only}


# ---------------------------------------------------------------- recall cross-ref (optional)
def load_recall_map(log_dir):
    rec = {}
    for f in os.listdir(log_dir):
        if f.startswith('self_verify_results__') and f.endswith('.json'):
            model = f[len('self_verify_results__'):-len('.json')]
            data = json.load(open(os.path.join(log_dir, f), encoding='utf-8'))
            for r in data:
                if r['is_ex_fail']:
                    rec.setdefault((r['dialog_id'], r['turn_id']), {})[model] = r['flagged']
    return rec


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='sparc', choices=['sparc', 'cosql'])
    ap.add_argument('--log_dir', default=None, help='override run dir (default: the CoE run)')
    a = ap.parse_args()
    log_dir = a.log_dir or os.path.join('log', a.dataset, RUN_NAME)
    schema = build_schema(os.path.join('data', a.dataset, 'tables.json'))

    errors = json.load(open(os.path.join(log_dir, 'errors.json'), encoding='utf-8'))
    ex_fail = [e for e in errors if e.get('ex_fail')]
    exfail_keys = {(e['dialog_id'], e['turn_id']) for e in ex_fail}
    by_key = {(e['dialog_id'], e['turn_id']): e for e in ex_fail}
    recall_map = load_recall_map(log_dir)
    models = sorted({m for v in recall_map.values() for m in v})

    # pass 1: classify
    rows = []
    for e in ex_fail:
        rows.append((e, classify(e, schema)))
    cls_by_key = {(e['dialog_id'], e['turn_id']): c for e, c in rows}

    # pass 2: cascade annotation
    for e, c in rows:
        prev_key = (e['dialog_id'], e['turn_id'] - 1)
        c['inherited'] = e['turn_id'] > 0 and prev_key in exfail_keys
        c['shared_prev'] = False
        if c['inherited'] and prev_key in cls_by_key:
            pc = cls_by_key[prev_key]
            cur = set(c['extra_tabs']) | set(c['extra_cols'])
            prv = set(pc['extra_tabs']) | set(pc['extra_cols'])
            c['shared_prev'] = bool(cur & prv)

    n = len(ex_fail)
    cats = Counter(c['cat'] for _, c in rows)
    print(f'\ndataset={a.dataset}  EX-fail turns analyzed: {n}\n')
    order = ['schema_table', 'schema_col', 'projection_only', 'value_only', 'logic_other', 'parse_fail']
    label = {
        'schema_table':    'schema-linking: wrong/missing TABLE in body',
        'schema_col':      'schema-linking: wrong/missing COLUMN in body',
        'projection_only': 'projection-only (body identical; SELECT differs)',
        'value_only':      'value-only (string literal; case-sensitive) -> V2',
        'logic_other':     'logic-other (agg/op/group/order/join/setop/limit/num)',
        'parse_fail':      'sql parse failed',
    }
    print('=== category breakdown (v2: body vs outer-SELECT separated) ===')
    for cname in order:
        if cats[cname]:
            inh = sum(1 for _, c in rows if c['cat'] == cname and c['inherited'])
            print(f'  {label[cname]:<56} {cats[cname]:3d} ({cats[cname]/n*100:4.1f}%)   inherited {inh}')

    hard = [(e, c) for e, c in rows if c['cat'] in ('schema_table', 'schema_col')]
    print(f'\n=== HARD linking errors (body diverges): {len(hard)} ({len(hard)/n*100:.1f}%) ===')
    if hard:
        exist = sum(1 for _, c in hard if not c['semantic'])
        fk = sum(1 for _, c in hard if c['fk_link'])
        sib = sum(1 for _, c in hard if c['sibling'])
        inh = sum(1 for _, c in hard if c['inherited'])
        shp = sum(1 for _, c in hard if c['shared_prev'])
        print(f'  existence (nonexistent element, V1):     {exist} ({exist/len(hard)*100:.0f}%)')
        print(f'  B-hint fk_link (extra tab FK-adjacent):   {fk} ({fk/len(hard)*100:.0f}%)')
        print(f'  B-hint sibling col (same-table swap):     {sib} ({sib/len(hard)*100:.0f}%)')
        print(f'  C inherited (prev turn also EX-fail):     {inh} ({inh/len(hard)*100:.0f}%)')
        print(f'    of which shares a wrong element w/prev: {shp}')
    case_only = sum(1 for _, c in rows if c['cat'] == 'value_only' and c['case_only'])
    if cats['value_only']:
        print(f'\n  value_only case-only subset: {case_only}/{cats["value_only"]}')

    if models:
        print(f'\n=== detection recall by category (self-verify judges) ===')
        cat_recall = {}
        for e, c in rows:
            flags = recall_map.get((e['dialog_id'], e['turn_id']), {})
            for m in models:
                cat_recall.setdefault(c['cat'], {}).setdefault(m, [0, 0])
                if m in flags:
                    cat_recall[c['cat']][m][1] += 1
                    cat_recall[c['cat']][m][0] += flags[m]
        print('  category'.ljust(40) + ''.join(m[:16].ljust(18) for m in models))
        for cname in order:
            if cname in cat_recall:
                cells = ''
                for m in models:
                    fl, tot = cat_recall[cname][m]
                    cells += (f'{fl}/{tot} ({fl/tot*100:.0f}%)' if tot else 'n/a').ljust(18)
                print(f'  {label[cname][:36]:<38}'[:40] + cells)

    print(f'\n=== sample HARD linking errors ===')
    for e, c in hard[:8]:
        print(f'\n  [{e["dialog_id"]}-{e["turn_id"]}] {e["db_id"]} :: {e["utterance"]}')
        print(f'    pred: {e["pred"]}')
        print(f'    gold: {e["gold"]}')
        print(f'    extra tabs={c["extra_tabs"]} cols={c["extra_cols"]} '
              f'fk_link={c["fk_link"]} sibling={c["sibling"]} inherited={c["inherited"]}')

    out = os.path.join(log_dir, 'error_type_analysis.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'counts': dict(cats), 'n': n, 'taxonomy': 'v2-body-vs-projection',
                   'per_sample': [{'dialog_id': e['dialog_id'], 'turn_id': e['turn_id'],
                                   'cat': c['cat'], 'semantic': c['semantic'],
                                   'inherited': c['inherited'], 'shared_prev': c['shared_prev'],
                                   'fk_link': c['fk_link'], 'sibling': c['sibling']}
                                  for e, c in rows]}, f, ensure_ascii=False, indent=2)
    print(f'\nSaved -> {out}')


if __name__ == '__main__':
    main()
