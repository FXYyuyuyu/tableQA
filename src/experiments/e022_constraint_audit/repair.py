#!/usr/bin/env python3
"""e022b: evidence-triggered CONTROLLED REPAIRS, offline re-scored (zero API).

Two refinements of the audit, directly implementing the user's framework:

R1 (K3'): join-support transfer FROM THE TRAINING SET (not instance similarity).
    tables.json FK annotations are incomplete (gold itself fired K3 on 1.7% of turns — e.g.
    flight_2 flights.Airline=airlines.uid is a real FK that isn't annotated). The empirical join
    support for a schema = FK edges ∪ same-name pairs ∪ join pairs actually used by TRAIN gold SQL
    on that db. A predicted join outside THAT set is much stronger evidence.
    Controlled repair: if the two joined tables have exactly one supported edge, rewrite the join
    condition to it. Deterministic AST edit; re-scored with official test-suite EX.

R2 (K4): fuzzy value snap via DB probe (adds new information; the case-only snap can't fix
    'Anguila'->'Anguilla'). If a WHERE string literal is not in the domain of any same-named
    column, probe the domain for a unique close value (difflib ratio >= 0.75, or containment);
    substitute; re-score. Cannot fire when the literal IS in domain, so clean turns are touched
    only when the fuzzy hit itself is wrong — exactly what fixed/broken counts measure.

Both repairs satisfy the three scientific-repair conditions: explicit-evidence trigger
(constraint violation), new information (train-gold support / DB value probe), and a stable,
offline-measurable response (official test-suite scorer before/after).

Usage: /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e022_constraint_audit/repair.py
"""
import difflib
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import sqlglot
from sqlglot import exp

from t2sql.genutil import ex_correct

import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument('--run', default='src/runs/e019_par_repro')
RUN = _ap.parse_args().run
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from audit import (load_schema, col_domains, parse, alias_map, join_pairs,   # noqa: E402
                   string_literals, NUM_RE)


# ---------- R1: train-gold join support ----------

def train_join_support(dataset, SCH):
    """{db_id: set of frozenset({(tab,col),(tab,col)})} observed in TRAIN gold SQL."""
    sup = defaultdict(set)
    train = json.load(open(f'data/{dataset}/train.json', encoding='utf-8'))
    for dlg in train:
        db = dlg['database_id']
        sch = SCH[db]
        for turn in dlg['interaction']:
            ast = parse(turn['query'])
            if ast is None:
                continue
            amap = alias_map(ast, sch['tables'])
            for pa, pb in join_pairs(ast, amap, sch):
                sup[db].add(frozenset((pa, pb)))
    return sup


def full_support(db, sch, tsup):
    s = {frozenset(p) for p in sch['fk']}
    s |= tsup.get(db, set())
    return s


def repair_join(sql, sch, support):
    """If a join equality is outside support and its two tables have exactly ONE supported edge,
    rewrite the equality to that edge. Returns (new_sql or None, n_violations, n_rewritten)."""
    ast = parse(sql)
    if ast is None:
        return None, 0, 0
    amap = alias_map(ast, sch['tables'])
    # tab -> alias actually used in this query (first seen)
    tab_alias = {}
    for t in ast.find_all(exp.Table):
        name = (t.name or '').lower()
        if name in sch['tables'] and name not in tab_alias:
            tab_alias[name] = (t.alias or t.name)
    # supported edges indexed by table pair
    by_pair = defaultdict(list)
    for edge in support:
        e = list(edge)
        if len(e) == 2:
            by_pair[frozenset((e[0][0], e[1][0]))].append((e[0], e[1]))
    nvio = nfix = 0
    def resolve(col):
        tab = (col.table or '').lower()
        tab = amap.get(tab, tab)
        name = (col.name or '').lower()
        if not tab:
            owners = [t for t in set(amap.values()) if name in sch['tab_cols'].get(t, set())]
            tab = owners[0] if len(owners) == 1 else ''
        return tab, name
    for eq in list(ast.find_all(exp.EQ)):
        l, r = eq.left, eq.right
        if not (isinstance(l, exp.Column) and isinstance(r, exp.Column)):
            continue
        tl, tr = resolve(l), resolve(r)
        if not (tl[0] and tr[0]) or tl[0] == tr[0]:
            continue
        if frozenset((tl, tr)) in support or tl[1] == tr[1]:
            continue
        nvio += 1
        edges = by_pair.get(frozenset((tl[0], tr[0])), [])
        if len(edges) == 1:
            (ea_t, ea_c), (eb_t, eb_c) = edges[0]
            qa = tab_alias.get(ea_t, ea_t)
            qb = tab_alias.get(eb_t, eb_t)
            eq.set('this', exp.column(ea_c, table=qa))
            eq.set('expression', exp.column(eb_c, table=qb))
            nfix += 1
    if nfix == 0:
        return None, nvio, 0
    try:
        return ast.sql(dialect='sqlite'), nvio, nfix
    except Exception:
        return None, nvio, nfix


# ---------- R2: fuzzy value snap ----------

def fuzzy_candidates(lit, domain):
    """Unique close value in domain, else None. Containment first, then difflib >= 0.75."""
    if not domain:
        return None
    if os.environ.get('R2_PREC') == '1':   # e268:拼写高度相似(≥0.85,领先 >0.05)优先于包含匹配(修 'Anguila'→'Ila'、截断成短库值)
        b = difflib.get_close_matches(lit, list(domain), n=2, cutoff=0.85)
        if b and (len(b) == 1 or difflib.SequenceMatcher(None, lit, b[0]).ratio() - difflib.SequenceMatcher(None, lit, b[1]).ratio() > 0.05):
            return b[0]
    contain = [v for v in domain if lit in v or v in lit]
    if len(contain) == 1:
        return contain[0]
    best = difflib.get_close_matches(lit, list(domain), n=2, cutoff=0.75)
    if len(best) >= 1 and (len(best) == 1 or
                           difflib.SequenceMatcher(None, lit, best[0]).ratio() -
                           difflib.SequenceMatcher(None, lit, best[1]).ratio() > 0.05):
        return best[0]
    return None


def exact_case(db_path, col, lowered):
    """Recover the exact-cased DB value for a lowered match."""
    import sqlite3
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        cur = conn.cursor()
        for (tab,) in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{tab}")').fetchall()]
            for c in cols:
                if c.lower() != col:
                    continue
                for (v,) in cur.execute(f'SELECT DISTINCT "{c}" FROM "{tab}" LIMIT 3000').fetchall():
                    if isinstance(v, str) and v.strip().lower() == lowered:
                        return v.strip()
    except Exception:
        pass
    return None


def repair_value(sql, db_path):
    """Substitute out-of-domain string literals with a unique fuzzy DB match. Skips LIKE
    (patterns are legitimately out-of-domain). Returns (new_sql or None, n_fired, n_sub)."""
    ast = parse(sql)
    if ast is None:
        return None, 0, 0
    dom = col_domains(db_path)
    nfired = nsub = 0
    for cmp_t in (exp.EQ, exp.NEQ):
        for node in ast.find_all(cmp_t):
            l, r = node.left, node.right
            col, lit_node = None, None
            if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string:
                col, lit_node = l, r
            elif isinstance(r, exp.Column) and isinstance(l, exp.Literal) and l.is_string:
                col, lit_node = r, l
            if col is None:
                continue
            lit = lit_node.this.strip()
            if NUM_RE.match(lit):
                continue
            cname = (col.name or '').lower()
            d = dom.get(cname)
            if d is None or lit.lower() in d:
                continue
            nfired += 1
            hit = fuzzy_candidates(lit.lower(), d)
            if hit is None:
                continue
            exactv = exact_case(db_path, cname, hit) or hit
            lit_node.set('this', exactv)
            nsub += 1
    if nsub == 0:
        return None, nfired, 0
    try:
        return ast.sql(dialect='sqlite'), nfired, nsub
    except Exception:
        return None, nfired, nsub


# ---------- driver ----------

def score_repair(name, turns, make_repair):
    print(f'\n===== {name} =====')
    fired = subbed = fixed = broken = still_wrong = 0
    wins, losses = [], []
    for t in turns:
        db = t['db_id']
        new_sql, nv, nf = make_repair(t)
        if nv:
            fired += 1
        if not new_sql:
            continue
        subbed += 1
        before = ex_correct(t['pred_sql'], t['gold'], db)
        after = ex_correct(new_sql, t['gold'], db)
        if after and not before:
            fixed += 1
            if len(wins) < 4:
                wins.append((db, t['question'][:55], t['pred_sql'][:90], new_sql[:90]))
        elif before and not after:
            broken += 1
            if len(losses) < 4:
                losses.append((db, t['question'][:55], t['pred_sql'][:90], new_sql[:90]))
        elif not after:
            still_wrong += 1
    n = len(turns)
    print(f'evidence fired: {fired}  repaired (rewrite produced): {subbed}')
    print(f'FIXED {fixed} | BROKEN {broken} | rewritten-but-still-wrong {still_wrong}')
    print(f'NET {fixed - broken:+d} turns = {100*(fixed-broken)/n:+.2f}pp on full dev')
    for tag, exs in (('WIN', wins), ('LOSS', losses)):
        for db, q, p, s in exs:
            print(f'  [{tag}] [{db}] {q}\n     pred: {p}\n     new : {s}')
    return fixed, broken


def main():
    SCH = load_schema('sparc')
    turns = [json.loads(l) for l in open(f'{RUN}/traces.jsonl', encoding='utf-8') if l.strip()]
    print(f'run={RUN}  turns={len(turns)}')

    tsup = train_join_support('sparc', SCH)
    print(f'train join support built: e.g. flight_2 -> {len(tsup.get("flight_2", set()))} edges')

    # refined K3' evidence quality first (how much does train support clean the fired set?)
    k3_fired = k3_wrong = 0
    for t in turns:
        sch = SCH[t['db_id']]
        sup = full_support(t['db_id'], sch, tsup)
        _, nv, _ = repair_join(t['pred_sql'], sch, sup)
        if nv:
            k3_fired += 1
            k3_wrong += (not ex_correct(t['pred_sql'], t['gold'], t['db_id']))
    base = sum(not ex_correct(t['pred_sql'], t['gold'], t['db_id']) for t in turns) / len(turns)
    if k3_fired:
        print(f"\nK3' (FK ∪ same-name ∪ TRAIN-gold joins): fired {k3_fired}, wrong {k3_wrong} "
              f"= {100*k3_wrong/k3_fired:.0f}% precision, lift {k3_wrong/k3_fired/base:.2f} "
              f"(raw K3 was 74%/2.11)")
    else:
        print("\nK3': fires on ZERO turns — train support covers every predicted join "
              "(the raw K3 fired set was entirely FK-annotation gaps)")

    score_repair("R1 join rewrite (evidence: K3'; info: train-gold support)", turns,
                 lambda t: repair_join(t['pred_sql'], SCH[t['db_id']],
                                       full_support(t['db_id'], SCH[t['db_id']], tsup)))
    score_repair("R2 fuzzy value snap (evidence: K4; info: DB domain probe)", turns,
                 lambda t: repair_value(t['pred_sql'],
                                        os.path.join('data', 'sparc', 'database',
                                                     t['db_id'], t['db_id'] + '.sqlite')))


if __name__ == '__main__':
    main()
