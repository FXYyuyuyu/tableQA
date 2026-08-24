"""
Error-type-driven verifier for multi-turn Text-to-SQL (training-free).
Ordered by the REAL CoE-SQL failure distribution on SParC (test-suite, n=313):
  Schema column 65.8% | Predicate 43.1% | JOIN 30.4% | Aggregation 25.6% | Schema table 23.3% | SetOp 8.6%
  => check the big, hard-checkable ones first (schema/value/join).

Wiring status (this file is the reference; main.py is the live entry):
  [WIRED]      V1 check_schema_existence  -> TABLE-SCOPE version (see below)
  [WIRED]      V2 check_value_grounding   -> complete-domain gated
  [WIRED]      V3 check_join_fk
  [NOT WIRED]  V4 check_cross_turn        -> kept for future use
  [NOT WIRED]  V5 SOFT_PROMPT             -> kept for future use

Live entry point used by main.py:
  repair_sql(initial_sql, gen_fn, schema, value_index, fk_pairs, exec_fn=..., max_rewrites=2)
    gen_fn(rewrite_prompt, wrong_sql) -> sql : hook into CoE-SQL generation + postprocess
    exec_fn(sql)                      -> (ok, err) : hook into sqlite execution

Data preparation (all from existing SParC resources, see builders at the bottom):
  schema       = build_schema_index(tables_json)             # V1
  fk_pairs     = build_fk_pairs(tables_json)                 # V3
  value_index  = build_value_index_for_db(db_path, db_entry) # V2 (lazy, per db)

Needs: pip install sqlglot.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from difflib import get_close_matches
import sqlglot
from sqlglot import exp

# ---------------------------------------------------------------- data types
@dataclass
class Violation:
    etype: str          # 'schema_col' | 'schema_tbl' | 'value' | 'join' | 'cross_turn' | 'exec'
    detail: str         # human-readable, fed verbatim into the rewrite prompt
    suggestion: str = ""  # the closest valid name/value -> direction, not a hard fix
    severity: str = "hard"

@dataclass
class Commitment:        # [V4, NOT WIRED] one carried constraint from a prior accepted SQL
    payload: str
    origin_turn: int
    node: exp.Expression | None = None

@dataclass
class LedgerState:       # [V4, NOT WIRED] accumulated dialogue state (parsed from accepted SQL ASTs)
    filters: list[Commitment] = field(default_factory=list)
    def add_filters(self, preds, turn):
        for p in preds:
            self.filters.append(Commitment(_canon(p), turn, p))

# ---------------------------------------------------------------- helpers
def parse(sql, dialect="sqlite"):
    return sqlglot.parse_one(sql, read=dialect)

def _canon(node):
    # normalize a predicate so  a = b  and  b = a  / alias diffs don't false-fire
    try:
        return sqlglot.parse_one(node.sql()).sql(normalize=True, comments=False).lower()
    except Exception:
        return node.sql().lower()

def _conjuncts(where):
    if where is None: return []
    n = where.this
    out = []
    def walk(x):
        if isinstance(x, exp.And): walk(x.left); walk(x.right)
        elif x is not None: out.append(x)
    walk(n); return out

# ---- [NEW] alias / table resolution, shared by the table-scope V1/V2/V3 ----
def _table_alias_map(ast):
    """Map every alias AND bare table name in the query -> real table name (lower).
    Union across subqueries (over-permissive = safe: we never false-fire on a
    qualifier we cannot resolve, e.g. a CTE/derived-table alias)."""
    amap = {}
    for t in ast.find_all(exp.Table):
        real = (t.name or "").lower()
        if not real:
            continue
        amap[real] = real
        if t.alias:
            amap[t.alias.lower()] = real
    return amap

def _query_tables(ast, schema):
    """Real tables referenced in this query's FROM/JOIN that exist in the schema."""
    return [(t.name or "").lower() for t in ast.find_all(exp.Table)
            if t.name and (t.name or "").lower() in schema]

def _is_quoted(col):
    """True when the column token came from a double-quoted identifier.
    In the sqlite dialect a double-quoted string value (e.g. "APG") parses as a
    Column, so a quoted token that is NOT in the schema is almost certainly a
    misparsed string literal -> we must not flag it as a missing column (V1)."""
    ident = col.this
    return bool(getattr(ident, "quoted", False))

# ================================================================ VERIFIER 1  [WIRED]
def check_schema_existence(sql, schema, dialect="sqlite", ast=None):
    """[V1 - TABLE-SCOPE version]  schema = {table_lower: set(col_lower)} for the CURRENT db.

    - any table in FROM/JOIN not in schema                       -> hard 'schema_tbl'
    - qualified column a.c : resolve a -> real table, c must be   -> else hard 'schema_col'
      in THAT table (table scope, not the global column union)
    - unqualified column c : must exist in SOME table referenced  -> else hard 'schema_col'
      by this query (the query's table scope)
    Skips '*' and unresolved/quoted tokens to avoid false positives.
    """
    ast = ast or parse(sql, dialect)
    v = []
    known = set(schema)
    amap = _table_alias_map(ast)
    scope = _query_tables(ast, schema)              # tables in this query that exist in schema
    # output aliases defined anywhere (e.g. "SourceAirport AS AirportCode", "COUNT(*) AS n"):
    # a later reference to such a name is valid even though it is not a base-table column.
    aliases = {(a.alias or "").lower() for a in ast.find_all(exp.Alias) if a.alias}

    # 1a. table existence
    for t in ast.find_all(exp.Table):
        nm = (t.name or "").lower()
        if nm and nm not in known:
            sug = get_close_matches(nm, list(known), n=1)
            v.append(Violation("schema_tbl",
                      f"table '{t.name}' does not exist in the database schema",
                      sug[0] if sug else ""))

    # 1b. column existence, scoped to the resolved/used tables
    for c in ast.find_all(exp.Column):
        name = c.name or ""
        if not name or name == "*":
            continue
        low = name.lower()
        qual = (c.table or "").lower()
        if qual:
            real = amap.get(qual)
            if real is None or real not in schema:
                continue                            # unresolved alias (subquery/CTE) -> skip
            targets = [real]
        else:
            targets = scope
        if not targets:
            continue
        if any(low in schema[t] for t in targets):
            continue
        if low in aliases:                          # a defined output alias (subquery/derived) -> skip
            continue
        if _is_quoted(c):                           # quoted token not in schema -> string value, skip
            continue
        pool = sorted({col for t in targets for col in schema[t]})
        sug = get_close_matches(low, pool, n=1)
        where = f"table '{targets[0]}'" if qual else "any of the queried tables"
        v.append(Violation("schema_col",
                  f"column '{name}' does not exist in {where}",
                  sug[0] if sug else ""))
    return v

# ================================================================ VERIFIER 2  [WIRED]
def check_value_grounding(sql, value_index, schema=None, dialect="sqlite", ast=None):
    """[V2 - value grounding, complete-domain gated]
    value_index = {(table_lower, col_lower): set(str values)} for the CURRENT db,
    containing ONLY low-cardinality columns whose FULL distinct domain was captured
    (<= cap). Presence in the index therefore means we know the complete domain, so a
    miss is a genuine out-of-domain value -- not a sampling artifact. High-cardinality
    columns are absent from the index => skipped (no false positives on names/ids/text).
    Matching is case-insensitive + whitespace-insensitive on purpose ('Jetblue' vs
    'JetBlue' is NOT an error).

    To avoid harmful rewrites we only flag a literal when a CLOSE valid value exists
    in the domain (the typo/case-skew case). A value that is simply absent with no near
    neighbour (e.g. WHERE state = 'Hawaii' that legitimately yields 0 rows) is NOT flagged."""
    ast = ast or parse(sql, dialect)
    v = []
    amap = _table_alias_map(ast)
    scope = _query_tables(ast, schema) if schema else None
    for eq in ast.find_all(exp.EQ):
        l, r = eq.left, eq.right                    # only the EQ's DIRECT operands (not nested subquery literals)
        col = l if isinstance(l, exp.Column) else (r if isinstance(r, exp.Column) else None)
        lit = r if isinstance(r, exp.Literal) else (l if isinstance(l, exp.Literal) else None)
        if col is None or lit is None or not lit.is_string:
            continue
        cname = (col.name or "").lower()
        qual = (col.table or "").lower()
        # resolve which (table,col) domain to check -- scoped to the query's FROM tables
        keys = []
        if qual and amap.get(qual):
            keys.append((amap[qual], cname))
        elif scope is not None:
            keys += [(t, cname) for t in scope if (t, cname) in value_index]
        else:
            keys += [(t, c) for (t, c) in value_index if c == cname]
        vals = next((value_index[k] for k in keys if k in value_index), None)
        if vals is None:
            continue                                # not a known complete-domain column -> skip
        low = {str(x).strip().lower() for x in vals}    # strip: DB values are often space-padded
        target = lit.this.strip().lower()
        if target in low:
            continue
        sug = get_close_matches(target, list(low), n=1)
        if not sug:                                 # no near neighbour -> likely a legit 0-row value, skip
            continue
        v.append(Violation("value",
                  f"value '{lit.this}' does not occur in column '{col.name}'", sug[0]))
    return v

# ================================================================ VERIFIER 3  [WIRED]
def check_join_fk(sql, fk_pairs, schema, dialect="sqlite", ast=None, pk_cols=frozenset()):
    """[V3 - join foreign-key legality]
    fk_pairs = set of frozenset({'t.c','t.c'}) declared in the CURRENT db schema.
    pk_cols  = set of 't.c' primary-key columns in the CURRENT db schema.
    - a JOIN ... ON equality between two real columns that is neither a declared FK
      nor anchored on a primary key -> hard 'join'
    - a table joined but never referenced anywhere -> soft 'join' (logged, non-gating)
    Only fires when BOTH sides resolve to real schema columns (avoids false positives).

    NOTE: SParC's tables.json frequently OMITS valid FKs (e.g. flights.Airline ->
    airlines.uid is undeclared). Accepting any PK-anchored join (the standard child->parent
    pattern) prevents false positives on those legitimate-but-undeclared joins, while still
    catching joins between two unrelated non-key columns."""
    ast = ast or parse(sql, dialect)
    v = []
    amap = _table_alias_map(ast)

    def colkey(c):
        t = amap.get((c.table or "").lower(), (c.table or "").lower())
        return t, (c.name or "").lower()

    for j in ast.find_all(exp.Join):
        on = j.args.get("on")
        eqs = [on] if isinstance(on, exp.EQ) else (list(on.find_all(exp.EQ)) if on else [])
        for eq in eqs:
            l, r = eq.left, eq.right
            if not (isinstance(l, exp.Column) and isinstance(r, exp.Column)):
                continue
            (lt, lc), (rt, rc) = colkey(l), colkey(r)
            # require both columns to resolve to real schema columns, else skip
            if lt not in schema or rt not in schema:
                continue
            if lc not in schema[lt] or rc not in schema[rt]:
                continue
            lk, rk = f"{lt}.{lc}", f"{rt}.{rc}"
            if frozenset({lk, rk}) in fk_pairs:           # declared FK -> legal
                continue
            if lk in pk_cols or rk in pk_cols:            # PK-anchored join -> legal
                continue
            v.append(Violation("join",
                      f"join condition {eq.sql()} is not a declared foreign key"))

    # redundant join (soft): a joined table never referenced by any qualified column
    used = {(c.table or "").lower() for c in ast.find_all(exp.Column) if c.table}
    tables = list(ast.find_all(exp.Table))
    if len(tables) > 1:
        for t in tables:
            nm = (t.alias or t.name or "").lower()
            if nm and nm not in used:
                v.append(Violation("join",
                          f"table '{t.name}' is joined but never referenced", severity="soft"))
    return v

# ================================================================ VERIFIER 4  [NOT WIRED]
def check_cross_turn(sql, ledger: LedgerState, question, dialect="sqlite"):
    """Targets cross-turn condition loss (execution can't see this). Kept for future use."""
    ast = parse(sql, dialect); v = []
    cand = {_canon(p) for p in _conjuncts(ast.find(exp.Where))}
    for c in ledger.filters:
        if c.payload in cand:                continue        # still present
        if _cancelled(question, c):          continue        # user dropped it this turn
        v.append(Violation("cross_turn",
                  f"constraint '{c.payload}' (set in turn {c.origin_turn}) dropped without a cancel cue"))
    return v

def _cancelled(question, c):
    cues = ("instead", "regardless", "rather than", "not just", " all ", " any ")
    return any(cue in f" {question.lower()} " for cue in cues)

# ================================================================ VERIFIER 5  [NOT WIRED]
SOFT_PROMPT = ("Avoid common aggregation/operator mistakes (COUNT vs SUM, group granularity); "
               "resolve pronouns against the entities established earlier; do not change clauses "
               "the question did not ask to change.")

# ================================================================ ORCHESTRATION
# [NEW] enabled set: only V1+V2+V3 wired for now (V4 cross_turn / V5 soft excluded)
DEFAULT_ENABLED = ("schema", "value", "join")

def verify(sql, schema, value_index, fk_pairs, dialect="sqlite", enabled=DEFAULT_ENABLED,
           pk_cols=frozenset()):
    """Run the enabled verifiers. Returns (hard_violations, soft_violations).
    Fully defensive: an unparseable SQL or a verifier bug NEVER gates the output."""
    try:
        ast = parse(sql, dialect)
    except Exception:
        return [], []                               # unparseable -> let it through
    vio = []
    if "schema" in enabled:
        try: vio += check_schema_existence(sql, schema, dialect, ast=ast)
        except Exception: pass
    if "value" in enabled:
        try: vio += check_value_grounding(sql, value_index, schema, dialect, ast=ast)
        except Exception: pass
    if "join" in enabled:
        try: vio += check_join_fk(sql, fk_pairs, schema, dialect, ast=ast, pk_cols=pk_cols)
        except Exception: pass
    hard = [x for x in vio if x.severity == "hard"]
    soft = [x for x in vio if x.severity == "soft"]
    return hard, soft

def build_rewrite_prompt(sql, hard_vios):
    """Targeted rewrite directive: names the specific offending item + closest valid candidate."""
    tagmap = {'schema_tbl': 'schema/table', 'schema_col': 'schema/column',
              'value': 'predicate value', 'join': 'join/foreign-key', 'exec': 'execution'}
    lines = []
    for x in hard_vios:
        tag = tagmap.get(x.etype, x.etype)
        s = f" (closest valid: {x.suggestion})" if x.suggestion else ""
        lines.append(f"- [{tag}] {x.detail}{s}")
    issues = "\n".join(lines)
    return ("The SQL you just produced has these verified problems against the database "
            "schema/contents:\n" + issues + "\n\nFix ONLY these specific problems and change "
            "nothing else. Return only the corrected SQL query.")

def repair_sql(initial_sql, gen_fn, schema, value_index, fk_pairs,
               exec_fn=None, max_rewrites=2, dialect="sqlite", enabled=DEFAULT_ENABLED,
               pk_cols=frozenset()):
    """[NEW] Wired orchestration (the practical 'answer_turn').
    gen_fn(rewrite_prompt, wrong_sql) -> sql : hook into CoE-SQL generation + postprocess.
    exec_fn(sql) -> (ok: bool, err: str|None)  : hook into sqlite execution (optional).
    Returns (final_sql, info) where info = {'n_rewrites', 'trace'}."""
    sql = initial_sql
    trace, n_rewrites = [], 0
    for attempt in range(max_rewrites + 1):
        hard, soft = verify(sql, schema, value_index, fk_pairs, dialect, enabled, pk_cols)
        if exec_fn is not None:
            ok, err = exec_fn(sql)
            if not ok and err:                      # real DB error -> precise extra signal
                hard = hard + [Violation("exec", f"the SQL fails to execute on the database: {err}")]
        trace.append({"attempt": attempt, "sql": sql,
                      "hard": [x.detail for x in hard], "soft": [x.detail for x in soft]})
        if not hard or attempt == max_rewrites:
            break
        new_sql = gen_fn(build_rewrite_prompt(sql, hard), sql)   # targeted rewrite
        if not new_sql or not new_sql.strip():
            break                                   # generation failed -> keep best-so-far
        sql = new_sql
        n_rewrites += 1
    return sql, {"n_rewrites": n_rewrites, "trace": trace}

# ============================================================ DATA PREPARATION  [NEW]
def build_schema_index(tables):
    """tables.json (parsed list) -> {db_id: {table_lower: set(col_lower)}}  (for V1)."""
    out = {}
    for db in tables:
        tabs, cols = db['table_names_original'], db['column_names_original']
        m = {t.lower(): set() for t in tabs}
        for ti, cname in cols:
            if ti < 0:                              # the '*' pseudo-column
                continue
            m[tabs[ti].lower()].add(cname.lower())
        out[db['db_id']] = m
    return out

def build_fk_pairs(tables):
    """tables.json (parsed list) -> {db_id: set(frozenset({'t.c','t.c'}))}  (for V3)."""
    out = {}
    for db in tables:
        tabs, cols = db['table_names_original'], db['column_names_original']
        pairs = set()
        for a, b in db.get('foreign_keys', []):
            ta, ca = tabs[cols[a][0]].lower(), cols[a][1].lower()
            tb, cb = tabs[cols[b][0]].lower(), cols[b][1].lower()
            pairs.add(frozenset({f"{ta}.{ca}", f"{tb}.{cb}"}))
        out[db['db_id']] = pairs
    return out

def build_pk_cols(tables):
    """tables.json (parsed list) -> {db_id: set('t.c')} primary-key columns  (for V3).
    Used to accept PK-anchored joins whose FK is undeclared in tables.json."""
    out = {}
    for db in tables:
        tabs, cols = db['table_names_original'], db['column_names_original']
        pks = set()
        for pk in db.get('primary_keys', []):
            for ci in (pk if isinstance(pk, list) else [pk]):   # composite PKs come as a list
                if cols[ci][0] >= 0:
                    pks.add(f"{tabs[cols[ci][0]].lower()}.{cols[ci][1].lower()}")
        out[db['db_id']] = pks
    return out

def build_value_index_for_db(db_path, db_entry, cap=200):
    """Sample the COMPLETE distinct domain of every low-cardinality column (for V2).
    Returns {(table_lower, col_lower): set(str)}. A column whose distinct count exceeds
    `cap` is treated as high-cardinality and OMITTED, so V2 never false-fires on it."""
    import sqlite3
    idx = {}
    tabs, cols = db_entry['table_names_original'], db_entry['column_names_original']
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: b.decode(errors='ignore')
        cur = conn.cursor()
    except Exception:
        return idx
    for ti, cname in cols:
        if ti < 0:
            continue
        tname = tabs[ti]
        try:
            cur.execute(f'SELECT DISTINCT "{cname}" FROM "{tname}" LIMIT {cap + 1}')
            rows = cur.fetchall()
        except Exception:
            continue
        vals = {str(r[0]).strip() for r in rows if r[0] is not None and str(r[0]).strip() != ''}
        if 0 < len(vals) <= cap:                    # complete, low-cardinality domain only
            idx[(tname.lower(), cname.lower())] = vals
    try: conn.close()
    except Exception: pass
    return idx

def try_execute(db_path, sql, timeout=15):
    """[exec_fn hook] run SQL on sqlite -> (ok: bool, err_message: str|None)."""
    import sqlite3
    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        conn.text_factory = lambda b: b.decode(errors='ignore')
        cur = conn.cursor()
        cur.execute(sql)
        cur.fetchall()
        return True, None
    except Exception as e:
        return False, str(e)
    finally:
        try:
            if conn is not None: conn.close()
        except Exception:
            pass
