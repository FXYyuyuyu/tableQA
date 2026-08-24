"""Constraint repair (R1 join->FK rewrite, R2 fuzzy value probe) as a reusable package
module. Ported verbatim from src/experiments/e022_constraint_audit/ (measured: +0.58pp post-hoc on
e017, cross-run stable, breakage 0-1). The Repairer caches schema/domains and is thread-safe for
read-mostly use (caches are dict writes of idempotent values).

Online use (e030): repairs applied BEFORE the turn commits to history, so a fixed turn also
unblocks downstream turns (cascade coefficient 2.75x — the post-hoc numbers never captured that).
"""
import difflib
import json
import os
import sqlite3
from collections import defaultdict

import sqlglot
from sqlglot import exp

NUM_RE = __import__('re').compile(r'^-?\d+(\.\d+)?$')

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

def fuzzy_candidates(lit, domain):
    """Unique close value in domain, else None. Containment first, then difflib >= 0.75."""
    if not domain:
        return None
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


class Repairer:
    """Caches schema + train join support once per dataset; applies R1 then R2."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.SCH = load_schema(dataset)
        self.tsup = train_join_support(dataset, self.SCH)

    def repair(self, sql, db_id):
        """Returns (repaired_sql, {'r1': bool, 'r2': bool}). repaired_sql == sql if nothing fired."""
        info = {'r1': False, 'r2': False}
        if not sql:
            return sql, info
        db_path = os.path.join('data', self.dataset, 'database', db_id, db_id + '.sqlite')
        sch = self.SCH.get(db_id)
        if sch is not None:
            s1, _, _ = repair_join(sql, sch, full_support(db_id, sch, self.tsup))
            if s1:
                sql, info['r1'] = s1, True
        s2, _, _ = repair_value(sql, db_path)
        if s2:
            sql, info['r2'] = s2, True
        return sql, info
