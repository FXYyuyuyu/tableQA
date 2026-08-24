"""Structured single-pass generation (e002).

Bet: replace CoE's free edit-chain CoT with an AUDITABLE structured plan that FORCES the model to
resolve, in order, the four things free CoT skips via its "can be written directly" shortcut —
coreference, schema linking, projection convention (H2), then the SQL. Same schema DDL + content
rows as the baseline (reuses legacy PromptMaker.get_db_prompt) so ONLY the reasoning format changes.

Output is labelled sections (not JSON) — robustly parseable by line, cheap for the model to follow
zero-shot on a strong base. The projection convention (H2, our one confirmed win) is a first-class
section so the model commits to it explicitly.
"""
from types import SimpleNamespace

from mtsql.common import bootstrap_paths

SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query, using the database schema and the previous turns.

Think in this exact structure and output these labelled lines in order (no extra prose):

INTENT: a self-contained rephrasing of the current question (resolve ellipsis using history).
OPERATION: one of REFINE (add//change a filter on the previous result), PROJECT (ask a related attribute of the previous entities), AGGREGATE (count/avg/... over them), SORT, COMPARE, SET (union/intersect/except), or SCRATCH (new independent question).
COREF: what each 'these/those/them/it/there/same' binds to in the history — or "none".
LINK: target tables and columns, e.g. tables=[flights, airlines]; cols=[flights.Airline, airlines.uid, airlines.Airline]; values=["JetBlue Airways" -> airlines.Airline].
PROJECTION: decide the SELECT list by this convention, then state it:
  - whole-entity question ("what/who are (all) the X", "show/list the X", "... ordered by ..."): SELECT * (or T.* of the entity table when joining);
  - a REFINE follow-up of such a query keeps the previous SELECT *;
  - named attributes: only those columns, in the asked order, no extra id/name/count;
  - "how many ...": a single COUNT column.
SQL: the final SQLite query on one line, starting with SELECT.

Emit exactly these labels once each; the SQL line is the last line."""

# [e007] 2nd convention family (from the TS-fail∧EX-pass audit): the benchmark PRESERVES row
# multiplicity. Models "helpfully" dedup (DISTINCT / IN-subquery) — right on the original db,
# wrong on test-suite replicas where joins produce duplicates that gold keeps.
MULTIPLICITY_RULE = """
Row-multiplicity convention (strict):
  - never add DISTINCT unless the question says "different/distinct/unique";
  - prefer explicit JOINs over IN (SELECT ...) subqueries;
  - keep duplicate rows produced by joins — do not deduplicate results."""

# [e004] Compact format demonstrations for weak models: H5/e003 showed small models under-follow
# RULES (proj_only = 39% of Qwen fails despite the convention being in SYSTEM) — they need EXAMPLES.
# Two toy-schema dialogs, ~450 tokens total, covering: whole-entity -> SELECT *; REFINE keeps *;
# how-many -> single COUNT; named attributes only; value binds to the NAME column (not id).
DEMOS = [
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (\n    Singer_ID number,\n    Name text,\n    Country text,\n    Age number\n)\nQuestion: What are all the singers?'},
    {'role': 'assistant', 'content': """INTENT: List all singers with all their information.
OPERATION: SCRATCH
COREF: none
LINK: tables=[singer]; cols=[]; values=[]
PROJECTION: whole-entity question -> SELECT *
SQL: SELECT * FROM singer"""},
    {'role': 'user', 'content': 'Question: Of these, which are from France?'},
    {'role': 'assistant', 'content': """INTENT: List all information of singers whose country is France.
OPERATION: REFINE
COREF: these -> the singers from the previous result
LINK: tables=[singer]; cols=[singer.Country]; values=["France" -> singer.Country]
PROJECTION: REFINE of a SELECT * query keeps SELECT *
SQL: SELECT * FROM singer WHERE Country = 'France'"""},
    {'role': 'user', 'content': 'Question: How many are there?'},
    {'role': 'assistant', 'content': """INTENT: Count the singers from France.
OPERATION: AGGREGATE
COREF: there -> singers from France (previous result)
LINK: tables=[singer]; cols=[singer.Country]; values=["France" -> singer.Country]
PROJECTION: how many -> a single COUNT column
SQL: SELECT COUNT(*) FROM singer WHERE Country = 'France'"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table employee (\n    Emp_ID number,\n    Name text,\n    Dept_ID number\n)\ncreate table department (\n    Dept_ID number,\n    Dept_Name text\n)\nQuestion: Show the names of employees in the Sales department.'},
    {'role': 'assistant', 'content': """INTENT: List the names of employees whose department is named Sales.
OPERATION: SCRATCH
COREF: none
LINK: tables=[employee, department]; cols=[employee.Name, employee.Dept_ID, department.Dept_ID, department.Dept_Name]; values=["Sales" -> department.Dept_Name]
PROJECTION: named attribute (names) -> only employee.Name, no extra columns
SQL: SELECT T1.Name FROM employee AS T1 JOIN department AS T2 ON T1.Dept_ID = T2.Dept_ID WHERE T2.Dept_Name = 'Sales'"""},
]

# ---- query-plan / divide-and-conquer variant (e043 sizing: 48 structural oracle-neg, 52% nested) ----
QUERY_PLAN_SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query.
First reason with an explicit QUERY PLAN that DECOMPOSES the problem, then assemble the SQL. Resolve
ellipsis/coreference (these/it/that/there) using the previous turns.
ENTITIES: the core table(s) the answer rows come from.
RELATIONS: how tables join (which column = which column). If the question needs a value computed over a
  group/all rows (an average, a max, a count to compare against), name that INNER sub-result explicitly.
OPERATIONS: the ordered steps — filter (WHERE), aggregate, group (GROUP BY / HAVING), sort/top-k
  (ORDER BY / LIMIT), set-op. For nested questions, WRITE THE INNER SUB-QUERY FIRST, then the OUTER
  query that uses it.
PROJECTION: whole-entity -> SELECT *; a refine of SELECT * keeps *; named attributes -> only those cols;
  "how many" -> single COUNT.
SQL: the final one-line SQLite query."""

QP_DEMOS = [
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (\n    Singer_ID number,\n    Name text,\n    Country text,\n    Age number\n)\nQuestion: What are the names of singers older than the average age?'},
    {'role': 'assistant', 'content': """ENTITIES: singer (the rows are singers).
RELATIONS: no join; needs an INNER sub-result = the average Age over ALL singers.
OPERATIONS:
  INNER: SELECT AVG(Age) FROM singer   (the average age)
  OUTER: filter singers whose Age > INNER.
PROJECTION: named attribute (names) -> only singer.Name.
SQL: SELECT Name FROM singer WHERE Age > (SELECT AVG(Age) FROM singer)"""},
    {'role': 'user', 'content': 'Question: How many are there?'},
    {'role': 'assistant', 'content': """ENTITIES: singer (the previous result set).
RELATIONS: none; reuse the same INNER average-age sub-result and filter.
OPERATIONS: aggregate COUNT over the singers older than the average.
PROJECTION: "how many" -> single COUNT.
SQL: SELECT COUNT(*) FROM singer WHERE Age > (SELECT AVG(Age) FROM singer)"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table employee (\n    Emp_ID number,\n    Name text,\n    Dept_ID number\n)\ncreate table department (\n    Dept_ID number,\n    Dept_Name text\n)\nQuestion: Show the names of employees in the Sales department.'},
    {'role': 'assistant', 'content': """ENTITIES: employee (the answer rows are employees).
RELATIONS: employee.Dept_ID = department.Dept_ID (join to reach the department name).
OPERATIONS: filter department.Dept_Name = 'Sales'.
PROJECTION: named attribute (names) -> only employee.Name.
SQL: SELECT T1.Name FROM employee AS T1 JOIN department AS T2 ON T1.Dept_ID = T2.Dept_ID WHERE T2.Dept_Name = 'Sales'"""},
]


# ---- e053: SKELETON-FIRST (structure planning before entity filling) ----
# Targets the 47% structural-error bucket (flat<->nested<->setop confusions). One extra committed step
# (STRUCTURE) forces the shape decision BEFORE the SQL, with an explicit rule for the confusable cases.
SKELETON_SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query.
Plan the query STRUCTURE first (the skeleton), THEN fill in the details. Output these labelled lines in order:

INTENT: a self-contained rephrasing of the current question (resolve ellipsis using the previous turns).
OPERATION: REFINE / PROJECT / AGGREGATE / SORT / COMPARE / SET / SCRATCH.
COREF: what each 'these/those/them/it/there/same' binds to in the history - or "none".
STRUCTURE: decide the SQL SKELETON. DEFAULT is a FLAT query (one SELECT) that JOINs tables as needed:
  - to use a column/value that lives in ANOTHER table (e.g. an airline name to filter flights, a city for an
    airport): JOIN the tables - this stays FLAT. Do NOT use a subquery just to reach another table.
  - use a NESTED subquery ONLY to compare a row against an AGGREGATE over a set ("older than the average",
    "the highest/lowest X", "more than the number of Y").
  - use a SET operation ONLY for an EXPLICIT combination of two conditions: "both A and B" -> INTERSECT,
    "A but not B" / "without" -> EXCEPT, "A or B" -> UNION. A single filter is NOT a set operation.
  - count/aggregate PER category ("for each", "per") -> GROUP BY.
  - otherwise -> plain FLAT.
  IMPORTANT for the skeleton's SELECT: if the question asks for the WHOLE entity
  ("what/who are (all) the X", "show/list the X", or a REFINE of such) the skeleton's SELECT is `*` (or T.*
  of the entity table when joining) - do NOT list named columns; only name columns when the question asks a
  specific attribute or "how many".
  Write: STRUCTURE: <flat | flat+join | nested(where) | setop(intersect|union|except) | groupby> then a
  one-line skeleton with __ placeholders, preferring JOINs, e.g. `SELECT __ FROM A JOIN B ON __ WHERE __`.
LINK: fill the skeleton - tables and columns, e.g. tables=[..]; cols=[..]; values=["X" -> t.c].
PROJECTION: whole-entity -> SELECT *; a REFINE of a SELECT * query keeps *; named attributes -> only those
  columns; "how many" -> a single COUNT.
SQL: the final SQLite query on one line, starting with SELECT, matching the STRUCTURE you chose.

Emit exactly these labels once each; the SQL line is last."""

SKELETON_DEMOS = [
    {'role': 'user', 'content': 'Database schema:\ncreate table flights (\n    FlightNo number,\n    Airline number,\n    SourceAirport text,\n    DestAirport text\n)\ncreate table airlines (\n    uid number,\n    Airline text,\n    Country text\n)\nQuestion: What are all the flights on JetBlue Airways?'},
    {'role': 'assistant', 'content': """INTENT: List all flights whose airline is JetBlue Airways.
OPERATION: SCRATCH
COREF: none
STRUCTURE: the airline NAME lives in another table (airlines), reached by a JOIN -> flat+join (NOT a subquery).
Skeleton: SELECT __ FROM flights JOIN airlines ON flights.Airline = airlines.uid WHERE airlines.Airline = __
LINK: tables=[flights, airlines]; cols=[flights.Airline, airlines.uid, airlines.Airline]; values=["JetBlue Airways" -> airlines.Airline]
PROJECTION: whole-entity (all flights) -> SELECT *
SQL: SELECT * FROM flights JOIN airlines ON flights.Airline = airlines.uid WHERE airlines.Airline = 'JetBlue Airways'"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (\n    Singer_ID number,\n    Name text,\n    Age number\n)\nQuestion: List the names of singers older than the average age.'},
    {'role': 'assistant', 'content': """INTENT: List names of singers whose age exceeds the average age of all singers.
OPERATION: SCRATCH
COREF: none
STRUCTURE: compare each row against an AGGREGATE (average age) over the set -> nested(where).
Skeleton: SELECT __ FROM singer WHERE Age > (SELECT AVG(Age) FROM singer)
LINK: tables=[singer]; cols=[singer.Name, singer.Age]; values=[]
PROJECTION: named attribute (names) -> only singer.Name
SQL: SELECT Name FROM singer WHERE Age > (SELECT AVG(Age) FROM singer)"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table countrylanguage (\n    CountryCode text,\n    Language text\n)\nQuestion: Which countries have both English and French?'},
    {'role': 'assistant', 'content': """INTENT: Country codes that have English as a language AND also French.
OPERATION: SET
COREF: none
STRUCTURE: EXPLICIT "both ... and" over two conditions -> setop(intersect).
Skeleton: SELECT __ FROM countrylanguage WHERE Language = 'English' INTERSECT SELECT __ FROM countrylanguage WHERE Language = 'French'
LINK: tables=[countrylanguage]; cols=[countrylanguage.CountryCode, countrylanguage.Language]; values=["English","French" -> countrylanguage.Language]
PROJECTION: named attribute (country codes) -> countrylanguage.CountryCode
SQL: SELECT CountryCode FROM countrylanguage WHERE Language = 'English' INTERSECT SELECT CountryCode FROM countrylanguage WHERE Language = 'French'"""},
]


# ============================== e008: state-carried history + binding component edits ==========
SYSTEM_V2 = """You translate the CURRENT question in a multi-turn conversation into one SQLite query. The dialogue history is given as committed [State] blocks (focus tables, constraints, projection, sql).

Think in this exact structure and output these labelled lines in order (no extra prose):

INTENT: a self-contained rephrasing of the current question (resolve ellipsis using the states).
OPERATION: one of REFINE, PROJECT, AGGREGATE, SORT, COMPARE, SET, SCRATCH.
COREF: what each 'these/those/them/it/there' binds to — or "none".
DECISION: inherit or scratch.
  - inherit: the current question transforms the PREVIOUS state's sql (refine it, count it, sort it, change its columns). You will specify EDITS and the system applies them to the previous sql.
  - scratch: independent question or a set operation — you write the full SQL yourself.
EDITS: (only when DECISION: inherit) one edit per line, using EXACTLY this vocabulary against the previous state's sql:
  select = <expr list or * or COUNT(*)>
  where += <condition>
  where -= <condition>
  where ~= <old condition> -> <new condition>
  group_by = <columns or none>
  having += <condition>
  order_by = <expr ASC|DESC or none>
  limit = <n or none>
PROJECTION: state the final SELECT list, following: whole-entity question -> SELECT *; a refine of a SELECT * query keeps *; named attributes -> only those columns; "how many" -> single COUNT.
SQL: the full final SQLite query on one line (when DECISION: inherit this is your prediction of the edited result, for verification).

Emit exactly these labels once each; the SQL line is the last line."""

# same two frozen toy dialogs as DEMOS, re-rendered in the state-inline + DECISION/EDITS format
DEMOS_V2 = [
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (\n    Singer_ID number,\n    Name text,\n    Country text,\n    Age number\n)\n\nDialogue so far:\n(first turn)\n\nCurrent question: What are all the singers?'},
    {'role': 'assistant', 'content': """INTENT: List all singers with all their information.
OPERATION: SCRATCH
COREF: none
DECISION: scratch
PROJECTION: whole-entity question -> SELECT *
SQL: SELECT * FROM singer"""},
    {'role': 'user', 'content': """Dialogue so far:
Q: What are all the singers?
[State]
focus: singer
projection: SELECT *
sql: SELECT * FROM singer

Current question: Of these, which are from France?"""},
    {'role': 'assistant', 'content': """INTENT: List all information of singers whose country is France.
OPERATION: REFINE
COREF: these -> the singers in the previous state
DECISION: inherit
EDITS:
where += Country = 'France'
PROJECTION: refine of SELECT * keeps SELECT *
SQL: SELECT * FROM singer WHERE Country = 'France'"""},
    {'role': 'user', 'content': """Dialogue so far:
Q: What are all the singers?
[State]
focus: singer
projection: SELECT *
sql: SELECT * FROM singer
Q: Of these, which are from France?
[State]
focus: singer
constraints: country eq France
projection: SELECT *
sql: SELECT * FROM singer WHERE Country = 'France'

Current question: How many are there?"""},
    {'role': 'assistant', 'content': """INTENT: Count the singers from France.
OPERATION: AGGREGATE
COREF: there -> singers from France (previous state)
DECISION: inherit
EDITS:
select = COUNT(*)
PROJECTION: how many -> a single COUNT column
SQL: SELECT COUNT(*) FROM singer WHERE Country = 'France'"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table employee (\n    Emp_ID number,\n    Name text,\n    Dept_ID number\n)\ncreate table department (\n    Dept_ID number,\n    Dept_Name text\n)\n\nDialogue so far:\n(first turn)\n\nCurrent question: Show the names of employees in the Sales department.'},
    {'role': 'assistant', 'content': """INTENT: List the names of employees whose department is named Sales.
OPERATION: SCRATCH
COREF: none
DECISION: scratch
PROJECTION: named attribute (names) -> only employee.Name
SQL: SELECT T1.Name FROM employee AS T1 JOIN department AS T2 ON T1.Dept_ID = T2.Dept_ID WHERE T2.Dept_Name = 'Sales'"""},
]


class StructuredPrompter:
    def __init__(self, cfg):
        bootstrap_paths()
        self.history_mode = getattr(cfg, 'history_mode', 'response')
        self.component_edit = getattr(cfg, 'component_edit', False)
        if getattr(cfg, 'skeleton', False):             # e053: skeleton-first (structure before fill)
            self._system = SKELETON_SYSTEM
            self._demos = SKELETON_DEMOS if getattr(cfg, 'structured_demos', False) else []
        elif getattr(cfg, 'query_plan', False):           # e043: divide-and-conquer plan (nested/join)
            self._system = QUERY_PLAN_SYSTEM
            self._demos = QP_DEMOS if getattr(cfg, 'structured_demos', False) else []
        elif getattr(cfg, 'rolestate', False):          # Rose-SQL C1: blueprint-first prompt+demos
            from mtsql.gen.rolestate_prompt import RS_SYSTEM, RS_DEMOS
            self._system, self._demos = RS_SYSTEM, RS_DEMOS
        elif self.component_edit:
            self._demos = DEMOS_V2 if getattr(cfg, 'structured_demos', False) else []
            self._system = SYSTEM_V2
        else:
            self._demos = DEMOS if getattr(cfg, 'structured_demos', False) else []
            self._system = SYSTEM + (MULTIPLICITY_RULE if getattr(cfg, 'multiplicity_rule', False) else '')
        from util.prompt import PromptMaker            # legacy: reuse schema DDL builder ONLY
        from util.example import Example
        self._args = SimpleNamespace(
            dataset=cfg.dataset, api_doc=False, pf='eot', content=3, dca=False,
            db=4, shot_per_db=4, static=16, coe=True, seed=42,
            gpt=cfg.model, api_key=cfg.api_key, base_url=cfg.base_url,
            proj_conv=False, proj_conv_mode='full', log_path=cfg.run_dir)
        Example.configuration(cfg.dataset)
        self._pm = PromptMaker(self._args)
        self._schema_mode = getattr(cfg, 'schema_mode', 'ddl')
        self.static = 0                                # no CoE few-shot numbering in structured mode
        self._trans_k = getattr(cfg, 'transition_k', 0)
        self._iso = getattr(cfg, 'transition_iso', False)   # C2: Role-State isomorphism filter
        self._trans_reason = getattr(cfg, 'transition_reasoning', False)  # C: Role-State trace in demos
        self._trans_embed = getattr(cfg, 'transition_embed', False)       # B: bge semantic retrieval
        self._trans_hybrid = getattr(cfg, 'transition_hybrid', False)     # e055: BM25 recall -> emb rerank
        self._trans_bm25 = getattr(cfg, "transition_bm25", False)
        if getattr(cfg, 'soft_shape', False):
            self._system = self._system + ("\n\nOptional hint (a norm, NOT a constraint): before the SQL, "
                "you may note in one short phrase the query SHAPE the question implies — a plain query, a "
                "grouped/aggregate query, a nested subquery (comparing to an average/max/count), or a set "
                "operation (both/and->intersect, but-not->except). Only if it helps; do not force it.")
        self._trans_derive = getattr(cfg, "transition_derive", False)
        self._trans_skeleton = getattr(cfg, "transition_skeleton", False)
        self._trans_turnaware = getattr(cfg, "transition_turnaware", False)
        self._trans_prevq = getattr(cfg, "transition_prevq", False)
        self._trans_firstop = getattr(cfg, "transition_firstop", False)
        self._trans_formbonus = getattr(cfg, "transition_formbonus", 0.0)
        self._hist_nothink = getattr(cfg, "history_nothink", False)
        self._tindex = None
        if self._trans_k > 0:                          # e008c'/C2: train gold transition retrieval
            from mtsql.planning.transition import TransitionIndex
            self._tindex = TransitionIndex(cfg.dataset)

    def build(self, db_id, interaction, keep_tables=None):
        """interaction: [{'utterance','query'?}...], last item = current question.
        history_mode='response': chat-style history, 'query' = carried structured response.
        history_mode='state':   history inlined into ONE user message as Q + [State] blocks
                                (avoids assistant-role format contamination); 'query' = state block.
        keep_tables: e042 schema pruning — set of lowercased table names to keep (None = full schema)."""
        if getattr(self, '_schema_mode', 'ddl') == 'mschema':      # e029: M-Schema representation
            from mtsql.schema.mschema import build_mschema
            schema = build_mschema(self._args.dataset, db_id)
        else:
            schema = self._pm.get_db_prompt(self._args, db_id, keep_tables=keep_tables)
        if self.history_mode in ('state', 'nl_only'):
            hist = interaction[:-1]
            if hist:
                lines = []
                for t in hist:
                    lines.append(f'Q: {t["utterance"]}')
                    if self.history_mode != 'nl_only':      # nl_only: DROP the SQL/state, keep only NL questions
                        lines.append(t.get('query', ''))
                hist_txt = '\n'.join(lines)
            else:
                hist_txt = '(first turn)'
            label = ('Previous questions (no SQL given — infer the current query from the question sequence)'
                     if self.history_mode == 'nl_only' else 'Dialogue so far')
            user = (f'Database schema:\n{schema}\n\n{label}:\n{hist_txt}\n\n'
                    f'Current question: {interaction[-1]["utterance"]}')
            return [{'role': 'system', 'content': self._system}] + list(self._demos) + \
                   [{'role': 'user', 'content': user}]
        msgs = [{'role': 'system', 'content': self._system}] + list(self._demos) + \
               [{'role': 'user', 'content': 'Database schema:\n' + schema}]
        for k, turn in enumerate(interaction):
            if k < len(interaction) - 1:
                msgs.append({'role': 'user', 'content': f'Question: {turn["utterance"]}'})
                _hq = turn.get('query', '')
                if getattr(self, '_hist_nothink', False):
                    import re as _re2
                    _hq = _re2.sub(r'(?s)<think>.*?</think>\s*', '', _hq).strip()
                msgs.append({'role': 'assistant', 'content': _hq})
            else:
                content = ''
                if self._tindex is not None:           # inject gold transition demos for THIS turn
                    from mtsql.planning.transition import render_demos
                    from mtsql.state.rolestate import vector as rs_vector
                    import re as _re
                    from_rs = None
                    if k > 0:                          # C2: isomorphism filter needs the 'from' state
                        prev = interaction[k - 1].get('query', '')
                        m = _re.search(r'(?im)^\s*SQL\s*:\s*(SELECT.+)$', prev) or \
                            _re.search(r'(SELECT.+)$', prev, _re.I | _re.S)
                        if m:
                            from_rs = rs_vector(m.group(1).strip())
                    prev_q = interaction[k - 1]['utterance'] if k > 0 else ''
                    if k == 0 and getattr(self, '_trans_turnaware', False):
                        ex = self._tindex.retrieve_first(turn['utterance'], self._trans_k,
                                                        by_op=getattr(self, '_trans_firstop', '') or False,
                                                        form_bonus=getattr(self, '_trans_formbonus', 0.0))
                    else:
                        ex = self._tindex.retrieve(turn['utterance'], self._trans_k,
                                                   from_rs=from_rs if self._iso else None,
                                                   embed=self._trans_embed, prev_q=prev_q,
                                                   hybrid=getattr(self, '_trans_hybrid', False),
                                                   bm25=getattr(self, '_trans_bm25', False))
                    content = render_demos(ex, with_reasoning=self._trans_reason,
                                           derive=getattr(self, "_trans_derive", False),
                                           skeleton=getattr(self, "_trans_skeleton", False),
                                           single_turn=(k == 0 and getattr(self, '_trans_turnaware', False)),
                                           show_prev_q=getattr(self, '_trans_prevq', False))
                msgs.append({'role': 'user', 'content': content + f'Question: {turn["utterance"]}'})
        return msgs
