#!/usr/bin/env python3
"""e022: CONSTRAINT-VIOLATION AUDIT (zero API) — can errors be reduced to computable violations of
abstract semantic constraints?

Framework (user, 2026-07-15): an error class is real only if (a) its members violate the SAME
abstract semantic constraint, computable from pred SQL + schema + DB (not surface similarity), and
(b) it responds stably to the SAME controlled repair. A repair action is scientific only if it adds
new information / changes the reasoning channel / is triggered by explicit evidence.

This script measures (a) for every constraint we can compute today, on full-dev traces:

  K1 exec_error      pred SQL fails to execute                       (trivially wrong; coverage only)
  K2 empty_result    executes but returns 0 rows                     (probe-able: is emptiness evidence?)
  K3 join_not_fk     a JOIN/implicit-join equality is outside the FK edge set and not same-name
  K4 value_not_in_domain  WHERE col = 'lit' where lit not in the domain of any same-named column
  K5 bare_agg_mix    aggregate mixed with non-aggregated select cols and no GROUP BY
  K6 type_mismatch   string literal compared to a numeric-typed column

For each constraint, four numbers decide everything:
  * fire rate on WRONG turns vs CLEAN turns  -> lift (discrimination; G0's lexical cues had ~1.0)
  * fire rate on GOLD SQL                    -> the false-invariant floor (if gold violates it, it
                                                is not a semantic invariant of this benchmark)
  * localization: among fired∧wrong, does the pred-vs-gold diff actually live in the clause the
    constraint points to? (else the trigger fires on a symptom, not the cause)

PRE-REGISTERED GATE (per constraint, to qualify as a repair trigger):
  lift >= 3  AND  fired∧wrong >= 20  AND  localization >= 60%  AND  gold-fire < 5%
Only qualifying constraints earn an evidence-conditioned repair experiment (the repair then injects
the probe evidence = new information, per the framework).

Usage: /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e022_constraint_audit/audit.py [--run src/runs/e019_par_repro]
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import sqlglot
from sqlglot import exp

from t2sql.genutil import ex_correct

NUM_RE = re.compile(r'^-?\d+(\.\d+)?$')


# ---------- schema: FK edges, column domains, column types ----------

def load_schema(dataset='sparc'):
    dbs = json.load(open(f'data/{dataset}/tables.json', encoding='utf-8'))
    out = {}
    for db in dbs:
        tabs = [t.lower() for t in db['table_names_original']]
        cols = [(c[0], c[1].lower()) for c in db['column_names_original']]
        types = db['column_types']
        fk = set()
        for a, b in db['foreign_keys']:
            ta, ca = tabs[cols[a][0]], cols[a][1]
            tb, cb = tabs[cols[b][0]], cols[b][1]
            fk.add(((ta, ca), (tb, cb)))
            fk.add(((tb, cb), (ta, ca)))
        col_types = defaultdict(set)                    # col name -> {types across tables}
        tab_cols = defaultdict(set)                     # table -> {col names}
        for (ti, cn), ty in zip(cols, types):
            if ti >= 0:
                col_types[cn].add(ty)
                tab_cols[tabs[ti]].add(cn)
        out[db['db_id']] = {'fk': fk, 'col_types': dict(col_types),
                            'tab_cols': dict(tab_cols), 'tables': set(tabs)}
    return out


_DOM_CACHE = {}

def col_domains(db_path):
    """{col_name_lower: set(lowered string values)} across all tables (name-merged: a literal is
    'in domain' if ANY same-named column holds it — conservative, keeps false fires low)."""
    if db_path in _DOM_CACHE:
        return _DOM_CACHE[db_path]
    import sqlite3
    dom = defaultdict(set)
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        cur = conn.cursor()
        for (tab,) in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            try:
                cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{tab}")').fetchall()]
                for col in cols:
                    for (v,) in cur.execute(
                            f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT 3000').fetchall():
                        if isinstance(v, str):
                            dom[col.lower()].add(v.strip().lower())
            except Exception:
                continue
        conn.close()
    except Exception:
        pass
    _DOM_CACHE[db_path] = dict(dom)
    return _DOM_CACHE[db_path]


# ---------- SQL structure ----------

def parse(sql):
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


def alias_map(ast, schema_tabs):
    m = {}
    for t in ast.find_all(exp.Table):
        name = (t.name or '').lower()
        if name in schema_tabs:
            m[(t.alias or t.name).lower()] = name
            m[name] = name
    return m


def join_pairs(ast, amap, sch):
    """All column-equality pairs that act as joins: ON conditions + WHERE col=col across tables."""
    pairs = []
    def resolve(col):
        tab = (col.table or '').lower()
        tab = amap.get(tab, tab)
        name = (col.name or '').lower()
        if not tab:                                     # unqualified: unique owner in query tables
            owners = [t for t in set(amap.values()) if name in sch['tab_cols'].get(t, set())]
            tab = owners[0] if len(owners) == 1 else ''
        return tab, name
    for eq in ast.find_all(exp.EQ):
        l, r = eq.left, eq.right
        if isinstance(l, exp.Column) and isinstance(r, exp.Column):
            tl, tr = resolve(l), resolve(r)
            if tl[0] and tr[0] and tl[0] != tr[0]:
                pairs.append((tl, tr))
    return pairs


def string_literals(ast):
    """[(col_name, literal)] for col <op> 'string' comparisons."""
    out = []
    for cmp_t in (exp.EQ, exp.NEQ, exp.Like):
        for node in ast.find_all(cmp_t):
            l, r = node.left, node.right
            col, lit = None, None
            if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string:
                col, lit = l, r
            elif isinstance(r, exp.Column) and isinstance(l, exp.Literal) and l.is_string:
                col, lit = r, l
            if col is not None and not NUM_RE.match(lit.this.strip()):
                out.append(((col.name or '').lower(), lit.this.strip().lower()))
    return out


# ---------- constraints ----------

def check(sql, tr, sch, db_path):
    """Return set of violated constraint ids for one SQL (independently of exec trace)."""
    v = set()
    ast = parse(sql)
    if ast is None:
        return v, None
    amap = alias_map(ast, sch['tables'])
    # K3: join outside FK support and not same-name
    for (ta, ca), (tb, cb) in join_pairs(ast, amap, sch):
        if ((ta, ca), (tb, cb)) not in sch['fk'] and ca != cb:
            v.add('K3_join_not_fk')
    # K4: string literal not in the domain of any same-named column
    dom = col_domains(db_path)
    for col, lit in string_literals(ast):
        d = dom.get(col)
        if d is not None and lit not in d:
            v.add('K4_value_not_in_domain')
    # K5: aggregate mixed with bare columns, no GROUP BY (SQLite silently picks an arbitrary row)
    sel = ast.find(exp.Select)
    if sel is not None and not sel.args.get('group'):
        has_agg = any(isinstance(f, exp.AggFunc) for e in sel.expressions for f in e.find_all(exp.AggFunc))
        bare = [e for e in sel.expressions
                if not list(e.find_all(exp.AggFunc)) and list(e.find_all(exp.Column))]
        if has_agg and bare:
            v.add('K5_bare_agg_mix')
    # K6: string literal compared to a numeric-only column
    for col, lit in string_literals(ast):
        tys = sch['col_types'].get(col)
        if tys and tys == {'number'}:
            v.add('K6_type_mismatch')
    return v, ast


def gold_diff_zone(pred, gold):
    """Which clause families differ between pred and gold (for localization)."""
    from mtsql.state import sql_state as S
    sp, sg = S.extract(pred), S.extract(gold)
    zones = set()
    if not (sp.parsed and sg.parsed):
        return {'unparsed'}
    if set(sp.tables) != set(sg.tables):
        zones.add('from_join')
    if [p[2] for p in sp.predicates] != [p[2] for p in sg.predicates] or \
       sorted(p[0] for p in sp.predicates) != sorted(p[0] for p in sg.predicates):
        zones.add('where')
    if (sorted(sp.sel_cols), sp.sel_star, sp.agg) != (sorted(sg.sel_cols), sg.sel_star, sg.agg):
        zones.add('select')
    if sorted(sp.group_by) != sorted(sg.group_by):
        zones.add('group')
    return zones


LOCALIZE = {'K3_join_not_fk': 'from_join', 'K4_value_not_in_domain': 'where',
            'K6_type_mismatch': 'where', 'K5_bare_agg_mix': 'select'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='src/runs/e019_par_repro')
    ap.add_argument('--dataset', default='sparc')
    a = ap.parse_args()
    SCH = load_schema(a.dataset)
    turns = [json.loads(l) for l in open(f'{a.run}/traces.jsonl', encoding='utf-8') if l.strip()]
    print(f'run={a.run}  turns={len(turns)}')

    stats = defaultdict(lambda: defaultdict(int))
    examples = defaultdict(list)
    n = wrong_n = 0
    for t in turns:
        db = t['db_id']
        db_path = os.path.join('data', a.dataset, 'database', db, db + '.sqlite')
        sch = SCH[db]
        pred, gold = t['pred_sql'], t['gold']
        correct = ex_correct(pred, gold, db)
        n += 1
        wrong_n += (not correct)

        vio, _ = check(pred, t, sch, db_path)
        if t['exec']['status'] != 'ok':
            vio.add('K1_exec_error')
        elif t['exec']['n_rows'] == 0:
            vio.add('K2_empty_result')
        gvio, _ = check(gold, t, sch, db_path)     # gold-side false-invariant floor

        zones = gold_diff_zone(pred, gold) if not correct else set()
        for k in vio:
            stats[k]['fired'] += 1
            stats[k]['fired_wrong'] += (not correct)
            if not correct and LOCALIZE.get(k) in zones:
                stats[k]['localized'] += 1
            if not correct and len(examples[k]) < 3:
                examples[k].append((db, t['question'][:60], pred[:100], gold[:100]))
        for k in gvio:
            stats[k]['gold_fired'] += 1
        # gold-side K2 (does gold return empty too? then emptiness is not evidence)
        if 'K2_empty_result' in vio:
            from t2sql import executor
            gex = executor.run(gold, db)
            if gex.status == 'ok' and gex.n_rows == 0:
                stats['K2_empty_result']['gold_fired'] += 1

    base = wrong_n / n
    print(f'\noverall: wrong {wrong_n}/{n} = {100*base:.1f}%  (test-suite EX)\n')
    print(f'{"constraint":24s} {"fired":>6s} {"f∧wrong":>8s} {"P(w|f)":>7s} {"lift":>5s} '
          f'{"recall":>7s} {"gold-fire":>9s} {"localized":>9s}  gate')
    for k in sorted(stats):
        s = stats[k]
        f, fw = s['fired'], s['fired_wrong']
        prec = fw / f if f else 0
        lift = prec / base if base else 0
        rec = fw / wrong_n if wrong_n else 0
        gf = s.get('gold_fired', 0)
        loc = s.get('localized', 0) / fw if fw else 0
        ok = (lift >= 3 and fw >= 20 and loc >= 0.6 and gf / n < 0.05)
        print(f'{k:24s} {f:6d} {fw:8d} {100*prec:6.0f}% {lift:5.2f} {100*rec:6.0f}% '
              f'{gf:5d} ({100*gf/n:3.1f}%) {100*loc:8.0f}%  {"** QUALIFIES **" if ok else "-"}')
    print('\ngate: lift>=3 AND fired∧wrong>=20 AND localized>=60% AND gold-fire<5%')
    for k, exs in sorted(examples.items()):
        print(f'\n--- {k} examples (fired ∧ wrong) ---')
        for db, q, p, g in exs:
            print(f'  [{db}] {q}\n    pred: {p}\n    gold: {g}')


if __name__ == '__main__':
    main()
