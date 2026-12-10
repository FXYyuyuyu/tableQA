"""Structured single-pass generation (e002).

Bet: replace CoE's free edit-chain CoT with an AUDITABLE structured plan that FORCES the model to
resolve, in order, the four things free CoT skips via its "can be written directly" shortcut —
coreference, schema linking, projection convention (H2), then the SQL. Same schema DDL + content
rows as the baseline (reuses legacy PromptMaker.get_db_prompt) so ONLY the reasoning format changes.

Output is labelled sections (not JSON) — robustly parseable by line, cheap for the model to follow
zero-shot on a strong base. The projection convention (H2, our one confirmed win) is a first-class
section so the model commits to it explicitly.
"""
import os
import re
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


# e171:给结构化示例的追问轮补上 CARRY 行(只在 shape_carry 开启时使用)
_CARRY_DEMO = {
    'Question: Of these, which are from France?':
        'CARRY: rows=narrowed (singers from France); columns=keep previous (*); grouping=keep (none); order/limit=keep (none); form=list, kept',
    'Question: How many are there?':
        'CARRY: rows=same (singers from France); columns=replace with COUNT(*); grouping=keep (none); order/limit=keep (none); form=count, changed',
}


def _with_carry(demos):
    out, last_q = [], None
    for m in demos:
        m = dict(m)
        if m['role'] == 'user':
            last_q = m['content'].split('\n')[-1]
        elif last_q in _CARRY_DEMO:
            lines = m['content'].split('\n')
            i = next(j for j, l in enumerate(lines) if l.startswith('COREF:'))
            m['content'] = '\n'.join(lines[:i + 1] + [_CARRY_DEMO[last_q]] + lines[i + 1:])
        out.append(m)
    return out


def _prev_shape_line(resp):
    """e171b:从上一轮回复里的 SQL 用 AST 算出其答案形状,给当前轮作对照(不让模型生成继承决定)。"""
    import re as _r
    m = _r.search(r'(?im)^\s*SQL\s*:\s*(SELECT.+)$', resp or '') or _r.search(r'(SELECT.+)$', resp or '', _r.I | _r.S)
    if not m:
        return ''
    try:
        import sqlglot
        from sqlglot import exp
        t = sqlglot.parse_one(m.group(1).strip(), read='sqlite')
        s = t if isinstance(t, exp.Select) else t.find(exp.Select)
        if s is None:
            return ''
        cols = ', '.join(e.sql() for e in s.expressions)
        tabs = ', '.join(sorted({x.name for x in t.find_all(exp.Table)}))
        aggs = [e for e in s.expressions if e.find(exp.AggFunc)]
        form = ('a count' if len(s.expressions) == 1 and s.expressions[0].find(exp.Count) and not s.args.get('group')
                else ('a single value' if aggs and len(aggs) == len(s.expressions) and not s.args.get('group') else 'a list'))
        grp = ', '.join(g.sql() for g in s.args['group'].expressions) if s.args.get('group') else 'none'
        order = s.args['order'].sql().replace('ORDER BY ', '') if s.args.get('order') else 'none'
        lim = s.args['limit'].expression.sql() if s.args.get('limit') is not None and s.args['limit'].expression is not None else 'none'
        setop = ' (combined with a set operation)' if isinstance(t, (exp.Union, exp.Intersect, exp.Except)) else ''
        return (f'Shape of the previous answer: rows from [{tabs}]{setop}; columns = {cols}; grouping = {grp}; '
                f'order = {order}; limit = {lim}; form = {form}. Keep each part only if the current question does not change it.\n')
    except Exception:
        return ''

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


from mtsql.planning.transition import _TLS as _TLS_T   # e147


# ------------------------------------------------------------------ e160:问句中出现的库内取值
_VH_IDX = {}
_VH_STOP = {'the', 'and', 'for', 'with', 'what', 'which', 'who', 'are', 'all', 'show', 'list', 'give', 'find', 'how', 'many',
            'that', 'this', 'those', 'these', 'them', 'their', 'have', 'has', 'was', 'were', 'from', 'each', 'number',
            'name', 'names', 'about', 'more', 'than', 'less', 'most', 'least', 'also', 'only', 'other', 'there', 'its'}


def _vh_index(dataset, db_id):
    """{小写值: {'表.列'}}:该库全部文本列的 distinct 取值(每列至多 3000)。"""
    key = (dataset, db_id)
    if key in _VH_IDX:
        return _VH_IDX[key]
    import sqlite3
    from mtsql.common import dataset_dir
    idx = {}
    p = os.path.join(dataset_dir(dataset), 'database', db_id, db_id + '.sqlite')
    try:
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
        con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for c in [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]:
                try:
                    for (v,) in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" LIMIT 3000').fetchall():
                        if isinstance(v, str) and v.strip() and not re.match(r'^-?[\d.]+$', v.strip()):
                            idx.setdefault(v.strip().lower(), set()).add(f'{t}.{c}')
                except Exception:
                    pass
        con.close()
    except Exception:
        pass
    _VH_IDX[key] = idx
    return idx


def _value_hint_line(dataset, db_id, question, max_items=8):
    """问句的 1-4 词片段与引号内字符串,与库内取值做完整值匹配(不区分大小写);返回提示行或空串。"""
    idx = _vh_index(dataset, db_id)
    if not idx:
        return ''
    q = question.strip()
    cands = [m.strip() for m in re.findall(r'["\u201c\u2018\'](.+?)["\u201d\u2019\']', q)]
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.&/']*", q)
    for n in (4, 3, 2, 1):
        for i in range(len(toks) - n + 1):
            g = ' '.join(toks[i:i + n])
            if n == 1 and (len(g) < 3 or g.lower() in _VH_STOP):
                continue
            cands.append(g)
    seen, out = set(), []
    for c in cands:
        k = c.lower().strip(" .?!,'")
        if not k or k in seen or k not in idx:
            continue
        seen.add(k)
        if any(k in s_ and k != s_ for s_ in seen):
            continue
        out.append(f"'{c.strip(' .?!,')}' -> {', '.join(sorted(idx[k]))}")
        if len(out) >= max_items:
            break
    return ('Values from the question found in the database (value -> table.column where it occurs): '
            + '; '.join(out) + '\n') if out else ''

_LB = {}


def _lesson_block(path, db_id, prev_q, q, k, steps=False, tindex=None, bucket=False, random_pick=False):
    """e208:按"上一问 + 本问"词元 Jaccard 检索 k 条他库失败轮的反思(错误 / 教训 / 正确 SQL)。train 上同库排除(transition._TLS.exclude_db)。"""
    import json as _j, re as _r
    if path not in _LB:
        B = []
        for l in open(path, encoding='utf-8'):
            x = _j.loads(l)
            if not x.get('lesson'): continue
            if x.get('noise', '').lower().startswith('yes'): continue   # e229:剔除反思判为标注噪声的条目
            x['_t'] = set(_r.findall(r'[a-z0-9]+', ((x['prev_q'][-1] if x['prev_q'] else '') + ' ' + x['q']).lower()))
            B.append(x)
        _LB[path] = B
    from mtsql.planning.transition import _TLS as _T
    ex = getattr(_T, 'exclude_db', None)
    key = set(_r.findall(r'[a-z0-9]+', (prev_q + ' ' + q).lower()))
    from mtsql.planning.transition import keep_db as _kd
    cand = [x for x in _LB[path] if x['db'] != db_id and x['db'] != ex and _kd(x['db'])]   # e272:分组
    if bucket:                                               # e221:只在与本轮同一转移类型的桶里检索(桶内不足 k 条时补全库)
        from mtsql.planning.transition import classify_op as _co
        op = _co(q); sub = [x for x in cand if x.get('op') == op]
        cand = sub if len(sub) >= k else cand
    if random_pick:                                          # e224 P:安慰剂——按问句固定种子随机抽 k 条
        import random as _rd, hashlib as _hl
        _rng = _rd.Random(int(_hl.md5((prev_q + '|' + q).encode()).hexdigest()[:8], 16))
        cand = _rng.sample(cand, min(k, len(cand)))
        key = set()
    if random_pick == 'fixed':                               # e225:固定文本对照——所有轮注入同样的 k 条
        cand = _LB[path][:k]
    if tindex is not None:                                   # e219:沿用链自身的 bge 检索(与转移示例同一编码口径)
        import numpy as _np
        from mtsql.planning.transition import pair_key as _pk
        qv = tindex._qvec(_pk(prev_q, q))
        if qv is not None:
            tindex._qvec('')                                 # 触发 train 向量表构建
            tm = getattr(tindex, '_trainq', None) or {}
            qv = _np.asarray(qv, dtype='float32')
            sc = []
            for x in cand:
                v = tm.get(_pk(x['prev_q'][-1] if x['prev_q'] else '', x['q']))
                if v is not None: sc.append((float(_np.dot(qv, _np.asarray(v, dtype='float32'))), x))
            if sc:
                top = [x for _, x in sorted(sc, key=lambda z: -z[0])[:k]]
                out = 'Lessons from mistakes made on similar questions in other databases (use the lesson, not their table names):\n'
                for x in top:
                    out += (f'- Question: {x["q"]}' + (f' (follow-up to: {x["prev_q"][-1]})' if x['prev_q'] else '') + '\n'
                            f'  Mistake: {x["mistake"]}\n  Lesson: {x["lesson"]}\n' +
                            (f'  Steps: {" ".join(x["steps"].split())}\n' if steps and x.get('steps') else '') + f'  Correct SQL: {x["gold"]}\n')
                return out + '\n'
    top = sorted(cand, key=lambda x: -len(key & x['_t']) / max(len(key | x['_t']), 1))[:k]
    if not top: return ''
    if any(x.get('render') for x in top) and not all(x.get('render') for x in top):   # e229:新旧条目混合,逐条渲染
        hd = next(x['header'] for x in top if x.get('header'))
        def _one(x):
            if x.get('render'): return x['render']
            return (f'- Question: {x["q"]}' + (f' (follow-up to: {x["prev_q"][-1]})' if x['prev_q'] else '') + '\n'
                    f'  Mistake: {x["mistake"]}\n  Lesson: {x["lesson"]}\n  Correct SQL: {x["gold"]}\n')
        return hd + ''.join(_one(x) for x in top) + '\n'
    if top[0].get('render'):                                 # e221:与库无关的转移形态(结构骨架 + 改动描述 + 教训);e225:库条目可自带 header
        return ((top[0].get('header') or 'Lessons from mistakes on similar follow-up questions in other databases. Table / column / value names are replaced by '
                'placeholders (T1, c1, v1); learn how the query should change from the previous one, not the names:\n')
                + ''.join(x['render'] for x in top) + '\n')
    out = 'Lessons from mistakes made on similar questions in other databases (use the lesson, not their table names):\n'
    for x in top:
        out += (f'- Question: {x["q"]}' + (f' (follow-up to: {x["prev_q"][-1]})' if x['prev_q'] else '') + '\n'
                f'  Mistake: {x["mistake"]}\n  Lesson: {x["lesson"]}\n' +
                (f'  Steps: {" ".join(x["steps"].split())}\n' if steps and x.get('steps') else '') + f'  Correct SQL: {x["gold"]}\n')
    return out + '\n'


def _nkey(a, b):
    return ' '.join((a or '').lower().split()) + ' || ' + ' '.join((b or '').lower().split())


_AMC = {}
_PMC = {}


_SBC = {}


def _synth_map(path):
    """e288:{库: [合成示例]}。"""
    if path not in _SBC:
        import json as _j
        M = {}
        for l in open(path, encoding='utf-8'):
            x = _j.loads(l)
            if x.get('kind') in ('first', 'follow'): M.setdefault(x['db'], []).append(x)
        _SBC[path] = M
    return _SBC[path]


_ODC = {}


def _oracle_demo_map(path):
    """e284:{"对话|轮": [示例 dict(prev_q / prev_sql / cur_q / cur_sql,可带 _prog)]}。"""
    if path not in _ODC:
        import json as _j
        _ODC[path] = _j.load(open(path, encoding='utf-8'))
    return _ODC[path]


def _prog_map(path):
    """e246:反推程式表(只收 SQL 行与正确 SQL 一致者)。"""
    if path not in _PMC:
        import json as _j
        _PMC[path] = {x['key']: x for x in map(_j.loads, open(path, encoding='utf-8')) if x.get('ok')}
    return _PMC[path]


def _attach_map(path):
    """e224 B1:经验库按 (上一问, 本问) 文本建索引,供挂到同一 train 转移示例上。"""
    if path not in _AMC:
        import json as _j
        M = {}
        for l in open(path, encoding='utf-8'):
            x = _j.loads(l)
            if x.get('lesson') and x.get('prev_q'): M[_nkey(x['prev_q'][-1], x['q'])] = x
        _AMC[path] = M
    return _AMC[path]


import re as _re2_ctx
_CB = {}
_SHK = ('SEL', 'FROM', 'WHERE', 'GROUP', 'HAVING', 'ORDER', 'LIMIT', 'NEST', 'SETOP')


_FPM = {}


def _first_prog_map(path):
    """e260:首轮反推程式表(只收 SQL 行与 gold 一致的条目)。"""
    if path not in _FPM:
        import json as _j
        _FPM[path] = {x['key']: x for x in map(_j.loads, open(path, encoding='utf-8')) if x.get('ok')}
    return _FPM[path]


def _shape(sql):
    """上一轮 SQL 的结构形状(各成分的规模 / 有无),用于按上下文结构检索追问经验(e226)。"""
    try:
        import sqlglot as _sg
        from sqlglot import exp as _e
        a = _sg.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return None
    if a is None: return None
    s = a.find(_e.Select)
    if s is None: return None
    w = s.args.get('where')
    return (len(s.expressions), len(list(a.find_all(_e.Table))), (len(list(w.find_all(_e.Condition))) if w is not None else 0) > 0,
            bool(s.args.get('group')), bool(s.args.get('having')), bool(s.args.get('order')), bool(s.args.get('limit')),
            len(list(a.find_all(_e.Select))) > 1, isinstance(a, (_e.Union, _e.Intersect, _e.Except)),
            tuple(sorted({f.key for f in a.find_all(_e.AggFunc)})))


def _ctx_lesson_block(path, db_id, prev_q, q, prev_sql, k, keep=''):
    """e226 追问专用经验:只用"与上下文有关、非标注噪声"的反思;打分 = 词元 Jaccard(上一问 + 本问)+ 0.5 × 本问与线索的 Jaccard
    + 0.3 × 上一轮 SQL 结构形状一致度;渲染为"上一问 → 追问(关系;线索)+ 规则",不带他库 SQL。"""
    import json as _j, re as _r
    tok = lambda s: set(_r.findall(r'[a-z0-9]+', (s or '').lower()))
    if path not in _CB:
        L = []
        for l in open(path, encoding='utf-8'):
            x = _j.loads(l)
            if not x.get('rule') or x.get('noise', '').lower().startswith('yes'): continue
            if x.get('ctx_ast', 'ctx') != 'ctx': continue        # 上下文相关性用 AST 判定(模型自评几乎全答 yes)
            x['_t'] = tok((x['prev_q'][-1] if x['prev_q'] else '') + ' ' + x['q']); x['_c'] = tok(x.get('cue', '')); x['_s'] = _shape(x.get('prev_gold'))
            L.append(x)
        _CB[path] = L
    from mtsql.planning.transition import _TLS as _T
    ex = getattr(_T, 'exclude_db', None)
    key, qt, sh = tok(prev_q + ' ' + q), tok(q), _shape(prev_sql)
    jac = lambda a, b: len(a & b) / max(len(a | b), 1)
    def score(x):
        s = jac(key, x['_t']) + 0.5 * jac(qt, x['_c'])
        if sh and x['_s']: s += 0.3 * sum(a == b for a, b in zip(sh, x['_s'])) / len(sh)
        return s
    top = sorted((x for x in _CB[path] if x['db'] != db_id and x['db'] != ex), key=lambda x: -score(x))[:k]
    if keep:                                                 # e230:只注入通过自验证的规则(用其验证时的规则文本)
        if keep not in _CB:
            _CB[keep] = {f'{y["key"][0]}|{y["key"][1]}': y for y in map(_j.loads, open(keep, encoding='utf-8'))}
        top = [dict(x, rule=_CB[keep][f'{x["key"][0]}|{x["key"][1]}']['rule']) for x in top if f'{x["key"][0]}|{x["key"][1]}' in _CB[keep]]
    if not top: return ''
    out = 'Lessons about follow-up questions from other conversations (how a follow-up should reuse or change the previous query):\n'
    for x in top:
        out += (f'- After "{x["prev_q"][-1]}", the follow-up "{x["q"]}" ({x.get("relation", "").rstrip(".")}; cue: {x.get("cue", "")}).\n'
                f'  Rule: {x["rule"]}\n')
    return out + '\n'


_SQL_OMIT = 'SQL: (omitted - it may be wrong; rebuild the query from the analysis above and the questions)'


def _drop_sql_line(text):
    """e196:把回复(think 之后部分)从最后一个以 SQL: 开头的行起替换为省略说明;其余内容原样保留。"""
    import re as _r
    head, sep, tail = (text or '').rpartition('</think>')
    body = tail if sep else (text or '')
    ms = list(_r.finditer(r'(?im)^\s*SQL\s*:', body))
    if not ms: return text
    body = body[:ms[-1].start()] + _SQL_OMIT
    return head + sep + body if sep else body


# e184:独立模式提示——此前各轮的答案不给(门控判定本链上一轮与池内其余链不一致)
_WITHHOLD_NOTE = ('Your answers to the previous questions are not shown because they may be wrong. Work out from the '
                  'previous questions alone which of their conditions, joins and grouping still apply, and answer the '
                  'current question with a complete query.\n')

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
        self._schema_profile = bool(getattr(cfg, 'schema_profile', False))   # e304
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
        self._allin = bool(getattr(cfg, 'allin_one', False))           # e147:全合一提示对照
        self._allin_bank = getattr(cfg, 'allin_bank', '')
        if self._allin:
            self._system = self._system + (
                '\n\nFor a FOLLOW-UP question, before the structured block: '
                '(1) restate it as ONE self-contained question that carries over every condition, ordering and grouping '
                'of the conversation that still applies; (2) decide the MINIMAL edit to the previous SQL (what to keep, '
                'change or add); (3) briefly plan the query (tables and joins, conditions, grouping/ordering, output '
                'columns). Then write the structured block and the SQL.')
        self._shape_scope = getattr(cfg, 'answer_shape_scope', 'all')    # e161/e170:'all' | 'followup'(首轮不加)| 'first'(只首轮)
        self._system_noshape = self._system
        if getattr(cfg, 'answer_shape', False):          # e160:答案形状先行
            self._system = self._system + (
                '\n\nBefore writing the SQL, settle the ANSWER SHAPE: (1) what one output row stands for '
                '(which entity, or one group per what); (2) exactly which attributes the question asks to show -- '
                'return only those; an aggregate used only for ordering or filtering is not shown unless the question '
                'asks for it; (3) whether the answer is a list, a single value, or a count; (4) the ordering and how '
                'many rows, if implied. Then write the query so that its output has exactly that shape.')
        if getattr(cfg, 'shape_carry', False):           # e171:追问轮显式"形状继承"中间结构
            _carry = ('\n\nOn a FOLLOW-UP question, add one line right after COREF, before LINK:\n'
                      'CARRY: compare the answer the current question asks for with the PREVIOUS turn\'s answer (its SQL and '
                      'PROJECTION in the history) and decide each part of the answer shape: rows=<same entities | narrowed | '
                      'different entities>; columns=<keep previous | replace with ... | add ...>; grouping=<keep | drop | '
                      'new: ...>; order/limit=<keep | drop | new: ...>; form=<list | single value | count>, <kept | changed>. '
                      'Keep a part only if the current question does not change it; then write PROJECTION and SQL consistent '
                      'with these decisions. On the FIRST question of the conversation there is no CARRY line.')
            self._system = self._system + _carry
            self._system_noshape = self._system_noshape + _carry
            self._demos = _with_carry(self._demos)
        self._prev_shape = bool(getattr(cfg, 'prev_shape_hint', False))  # e171b
        self._prev_shape_src = {}                                         # e172:上一轮 SQL 取自池选答案(键 = 库 + 截至上一轮的问句序列)
        if getattr(cfg, 'prev_shape_source', ''):
            import json as _json
            self._prev_shape_src = _json.load(open(cfg.prev_shape_source, encoding='utf-8'))
        self._value_hints = bool(getattr(cfg, 'value_hints', False))   # e160:问句中的库内取值
        self._vh_scope = getattr(cfg, 'value_hints_scope', 'all')     # e161/e170:'all' | 'first'(只在首轮加)| 'followup'(只追问轮)
        self._dataset = cfg.dataset
        self._lesson_bank = getattr(cfg, 'lesson_bank', '')             # e208
        self._lesson_k = int(getattr(cfg, 'lesson_k', 3) or 3)
        self._lesson_steps = bool(getattr(cfg, 'lesson_steps', False))   # e211:注入解题步骤
        self._lesson_scope = getattr(cfg, 'lesson_scope', 'all')            # e215:'all' | 'first'
        self._lesson_bank_follow = getattr(cfg, 'lesson_bank_follow', '')  # e218:追问轮另用的经验库
        self._lesson_follow_bucket = bool(getattr(cfg, 'lesson_follow_bucket', False))   # e221
        self._lesson_follow_random = getattr(cfg, 'lesson_follow_random', False)   # e224 P;e225 'fixed'
        self._lesson_attach = getattr(cfg, 'lesson_attach', '')                           # e224 B1
        self._lesson_ctx_bank = getattr(cfg, 'lesson_ctx_bank', '')                       # e226
        self._lesson_ctx_keep = getattr(cfg, 'lesson_ctx_keep', '')                       # e230
        self._trans_struct = float(getattr(cfg, 'transition_struct', 0.0) or 0.0)         # e233
        self._hist_keep_fields = getattr(cfg, 'history_keep_fields', '')                  # e244
        self._trans_program = getattr(cfg, 'transition_program', '')                      # e246
        self._oracle_demos = getattr(cfg, 'oracle_demos', '')                               # e284
        self._synth_bank = getattr(cfg, 'synth_bank', ''); self._synth_k = int(getattr(cfg, 'synth_k', 2) or 2)   # e288
        self._first_program = getattr(cfg, 'first_program', '')                           # e260
        self._lesson_retr = getattr(cfg, 'lesson_retr', 'lex')               # e219:'lex' | 'own'(沿用链自身检索器:bge 链用 bge)
        self._hist_think_visible = int(getattr(cfg, 'history_think_visible', 0) or 0)   # e136
        self._hist_window = int(getattr(cfg, 'history_window', 0) or 0)                # e133:历史窗口
        self._hist_win_keepq = bool(getattr(cfg, 'history_window_keep_q', False))       # e134:窗口外保留问句
        self._hist_keep_last = int(getattr(cfg, 'history_nothink_keep_last', 0) or 0)   # e130 形态1
        self._hist_think_chars = int(getattr(cfg, 'history_think_chars', 0) or 0)       # e130 形态2
        self._tindex = None
        if self._trans_k > 0:                          # e008c'/C2: train gold transition retrieval
            from mtsql.planning.transition import TransitionIndex
            self._tindex = TransitionIndex(cfg.dataset)

    def build(self, db_id, interaction, keep_tables=None):
        """interaction: [{'utterance','query'?}...], last item = current question.
        history_mode='response': chat-style history, 'query' = carried structured response.
        history_mode='state':   history inlined into ONE user message as Q + [State] blocks
                                (avoids assistant-role format contamination); 'query' = state block.
        history_mode='exec':    same inlined shape, but 'query' = previous SQL + WHAT IT RETURNED
                                (row/column count + a few sample rows, or the error). The only
                                history representation that carries execution grounding — every
                                other route re-reads its own text. Built by the runner.
        keep_tables: e042 schema pruning — set of lowercased table names to keep (None = full schema)."""
        if getattr(self, '_schema_mode', 'ddl') == 'mschema':      # e029: M-Schema representation
            from mtsql.schema.mschema import build_mschema
            schema = build_mschema(self._args.dataset, db_id)
        else:
            schema = self._pm.get_db_prompt(self._args, db_id, keep_tables=keep_tables)
        if getattr(self, '_schema_profile', False):              # e304:建表语句后附列画像
            from mtsql.schema.profile import column_profile
            schema = schema + '\n' + column_profile(self._args.dataset, db_id, keep_tables)
        if self.history_mode in ('state', 'nl_only', 'exec'):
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
            label = {'nl_only': 'Previous questions (no SQL given — infer the current query from the '
                                'question sequence)',
                     'exec': 'Dialogue so far — each previous query is followed by what it actually '
                             'returned on this database. Use that evidence: if a previous result looks '
                             'wrong for its question, do not build on it',
                     }.get(self.history_mode, 'Dialogue so far')
            user = (f'Database schema:\n{schema}\n\n{label}:\n{hist_txt}\n\n'
                    f'Current question: {interaction[-1]["utterance"]}')
            return [{'role': 'system', 'content': self._system}] + list(self._demos) + \
                   [{'role': 'user', 'content': user}]
        _sys = self._system
        if getattr(self, '_shape_scope', 'all') == 'followup' and len(interaction) <= 1:
            _sys = self._system_noshape                         # e161:首轮不加形状指令
        if getattr(self, '_shape_scope', 'all') == 'first' and len(interaction) > 1:
            _sys = self._system_noshape                         # e170:只在首轮加形状指令
        msgs = [{'role': 'system', 'content': _sys}] + list(self._demos) + \
               [{'role': 'user', 'content': 'Database schema:\n' + schema}]
        _win = int(getattr(self, '_hist_window', 0) or 0)      # e133:只保留最近 K 轮历史
        _wh = bool(interaction and interaction[-1].get('_withhold'))   # e184:独立模式——不给此前各轮的答案
        _whs = bool(interaction and interaction[-1].get('_withhold_sql'))   # e196:只撤上一轮 SQL
        for k, turn in enumerate(interaction):
            if k < len(interaction) - 1:
                if _wh:
                    msgs.append({'role': 'user', 'content': f'Question: {turn["utterance"]}'})
                    continue
                _old = _win and (len(interaction) - 1) - k > _win
                if _old and not getattr(self, '_hist_win_keepq', False):
                    continue                                    # 整轮丢弃(问句与回复都不给)
                msgs.append({'role': 'user', 'content': f'Question: {turn["utterance"]}'})
                if _old:                                        # e134:窗口外只留问句,不给回复
                    continue
                _hq = turn.get('query', '')
                import re as _re2
                _dist = (len(interaction) - 1) - k          # e130: 距当前轮的距离(1 = 上一轮)
                _keep = getattr(self, '_hist_keep_last', 0)  # e130 形态1:最近 K 轮保留完整推理,更早的抽掉
                _nch = getattr(self, '_hist_think_chars', 0)  # e130 形态2:推理只保留尾部 N 字符
                _vis = getattr(self, '_hist_think_visible', 0)   # e136:把推理转成模板不会删的可见文本
                if _vis:
                    def _mk(m):
                        b = m.group(1).strip()
                        return 'REASONING: ' + (b if _vis < 0 or len(b) <= _vis else '…' + b[-_vis:]) + '\n'
                    _hq = _re2.sub(r'(?s)<think>(.*?)</think>\s*', _mk, _hq).strip()
                elif getattr(self, '_hist_nothink', False) or (_keep and _dist > _keep):
                    _hq = _re2.sub(r'(?s)<think>.*?</think>\s*', '', _hq).strip()
                elif _nch:
                    def _trunc(m):
                        b = m.group(1).strip()
                        return '<think>\n' + (b if len(b) <= _nch else '…' + b[-_nch:]) + '\n</think>\n\n'
                    _hq = _re2.sub(r'(?s)<think>(.*?)</think>\s*', _trunc, _hq).strip()
                _kf = getattr(self, '_hist_keep_fields', '')
                if _kf:                                            # e244:历史只保留指定程式字段(think 已被模板删除,这里只动可见的程式行)
                    _keep = tuple(f.strip().upper() + ':' for f in _kf.split(',') if f.strip())
                    _hq = '\n'.join(l for l in _re2.sub(r'(?s)<think>.*?</think>\s*', '', _hq).strip().split('\n') if l.strip().upper().startswith(_keep))
                if _whs and _dist == 1:                            # e196:只撤上一轮的 SQL 行,其余分析保留
                    _hq = _drop_sql_line(_hq)
                msgs.append({'role': 'assistant', 'content': _hq})
            else:
                content = ''
                if self._tindex is not None:           # inject gold transition demos for THIS turn
                    from mtsql.planning.transition import render_demos
                    from mtsql.state.rolestate import vector as rs_vector
                    import re as _re
                    from_rs = None
                    if k > 0 and not _wh:              # C2: isomorphism filter needs the 'from' state
                        prev = interaction[k - 1].get('query', '')
                        m = _re.search(r'(?im)^\s*SQL\s*:\s*(SELECT.+)$', prev) or \
                            _re.search(r'(SELECT.+)$', prev, _re.I | _re.S)
                        if m:
                            from_rs = rs_vector(m.group(1).strip())
                    prev_q = interaction[k - 1]['utterance'] if k > 0 else ''
                    _xl = getattr(_TLS_T, 'excl', None)            # e285:同库上界时多取再过滤
                    _kk = self._trans_k * (6 if _xl else 1)
                    if k == 0 and getattr(self, '_trans_turnaware', False):
                        ex = self._tindex.retrieve_first(turn['utterance'], _kk,
                                                        by_op=getattr(self, '_trans_firstop', '') or False,
                                                        form_bonus=getattr(self, '_trans_formbonus', 0.0),
                                                        embed=self._trans_embed,   # e120:首轮也用本通道的检索器
                                                        skel_ref=getattr(_TLS_T, 'first_skel_ref', None))   # e264:DAIL 式骨架两阶段
                    else:
                        _ws = float(getattr(self, '_trans_struct', 0.0) or 0.0)
                        ex = self._tindex.retrieve(turn['utterance'], _kk * (6 if _ws > 0 else 1),
                                                   from_rs=from_rs if self._iso else None,
                                                   embed=self._trans_embed, prev_q=prev_q,
                                                   hybrid=getattr(self, '_trans_hybrid', False),
                                                   bm25=getattr(self, '_trans_bm25', False))
                        if _ws > 0 and ex:                  # e233:按上一轮 SQL 结构形状一致度软重排(原检索名次分 + 权重 × 形状一致度)
                            _ps = _shape(m.group(1).strip()) if (k > 0 and not _wh and m) else None
                            if _ps:
                                _sim = lambda e: (lambda s2: sum(a == b for a, b in zip(_ps, s2)) / len(_ps) if s2 else 0.0)(_shape(e['prev_sql']))
                                _sc = sorted(range(len(ex)), key=lambda i: (-((1 - i / len(ex)) + _ws * _sim(ex[i])), i)); ex = [ex[i] for i in _sc]
                            ex = ex[:self._trans_k]
                    if _xl:                                   # e285:去掉本对话自身的问句 / gold SQL;strict 再去掉与本对话问句近似重复(词 Jaccard ≥0.5)的示例
                        _mode, _qs, _ss = _xl
                        _nz = lambda s: ' '.join((s or '').lower().split()).rstrip(';').strip()
                        _tk = lambda s: set(_re.findall(r'[a-z0-9]+', (s or '').lower()))
                        _qt = [_tk(x) for x in _qs]
                        def _bad(e):
                            if _nz(e.get('cur_q')) in _qs or _nz(e.get('prev_q')) in _qs or _nz(e.get('cur_sql')) in _ss: return True
                            if _mode == 'strict':
                                a = _tk(e.get('cur_q'))
                                return any(len(a & b) / max(len(a | b), 1) >= 0.5 for b in _qt)
                            return False
                        ex = [e for e in ex if not _bad(e)][:self._trans_k]
                    if getattr(self, '_synth_bank', ''):     # e288:目标库合成示例(只用目标库生成,不碰 gold)—— 按问句相似取 2 个同库示例,替换检索结果末尾 2 个
                        _SB = [x for x in _synth_map(self._synth_bank).get(db_id, []) if x['kind'] == ('first' if k == 0 else 'follow')]
                        if _SB:
                            _tk2 = lambda s: set(_re.findall(r'[a-z0-9]+', (s or '').lower()))
                            _key = _tk2(turn['utterance']) | (_tk2(prev_q) if k > 0 else set())
                            _top = sorted(_SB, key=lambda x: -len(_key & (_tk2(x['cur_q']) | _tk2(x['prev_q']))) / max(len(_key | _tk2(x['cur_q']) | _tk2(x['prev_q'])), 1))[:int(getattr(self, '_synth_k', 2))]
                            ex = ex[:max(0, len(ex) - len(_top))] + [dict(x) for x in _top]
                    if getattr(self, '_oracle_demos', ''):   # e284:上界实验 —— 该轮的 2 个结构对口示例(可带 _prog 反推推理)替换检索结果末尾 2 个
                        _OD = _oracle_demo_map(self._oracle_demos).get(getattr(_TLS_T, 'cur_key', None))
                        if _OD: ex = ex[:max(0, len(ex) - len(_OD))] + list(_OD)
                    if k == 0 and getattr(self, '_first_program', '') and getattr(self, '_trans_turnaware', False):   # e260:首轮示例附反推程式
                        _FP = _first_prog_map(self._first_program)
                        _nf = lambda s: ' '.join((s or '').lower().split()).rstrip(';').strip()
                        ex = [dict(e, _prog=_FP.get(_nf(e['cur_q']) + ' || ' + _nf(e['cur_sql']))) for e in ex]
                    if k > 0 and getattr(self, '_trans_program', ''):   # e246:示例附反推程式
                        _PM = _prog_map(self._trans_program)
                        _nk = lambda s: ' '.join((s or '').lower().split())
                        ex = [dict(e, _prog=_PM.get(_nk(e['prev_q']) + ' || ' + _nk(e['cur_q']) + ' || ' + _nk(e['cur_sql']))) for e in ex]
                    if k > 0 and getattr(self, '_lesson_attach', ''):   # e224 B1:示例所在 train 轮若有失败反思,挂在该示例下
                        _AM = _attach_map(self._lesson_attach)
                        ex = [dict(e, _lesson=_AM.get(_nkey(e['prev_q'], e['cur_q']))) for e in ex]
                    content = render_demos(ex, with_reasoning=self._trans_reason,
                                           derive=getattr(self, "_trans_derive", False),
                                           skeleton=getattr(self, "_trans_skeleton", False),
                                           single_turn=(k == 0 and getattr(self, '_trans_turnaware', False)),
                                           show_prev_q=getattr(self, '_trans_prevq', False))
                if getattr(self, '_allin', False) and k > 0 and self._allin_bank:
                    from mtsql.gen.paradigms import _rw_bank, _toks as _tk
                    _B = _rw_bank(self._allin_bank)
                    _ex = getattr(_TLS_T, 'exclude_db', None)
                    if _ex: _B = [r for r in _B if r.get('db') != _ex]
                    _key = _tk(interaction[k - 1]['utterance'] + ' ' + turn['utterance'])
                    _top = sorted(_B, key=lambda r: -len(_key & r['_t']) / max(len(_key | r['_t']), 1))[:4]
                    content += ('Examples of rewriting a follow-up into a self-contained question and answering it:\n' +
                                '\n'.join(f'Previous question: {r["prev_q"]}\nPrevious SQL: {r["prev_sql"]}\n'
                                           f'Follow-up: {r["cur_q"]}\nSelf-contained: {r["sc"]}\nSQL: {r["gold"]}\n' for r in _top) + '\n')
                _vs = getattr(self, '_vh_scope', 'all')              # e170:'followup' = 只在追问轮加
                if getattr(self, '_value_hints', False) and (_vs == 'all' or (_vs == 'first' and k == 0) or (_vs == 'followup' and k > 0)):
                    content += _value_hint_line(self._dataset, db_id, turn['utterance'])
                if getattr(self, '_prev_shape', False) and k > 0:   # e171b:上一轮答案形状(由上一轮 SQL 确定性算出,作输入)
                    _pk = db_id + '\x1f' + '\x1f'.join(u['utterance'] for u in interaction[:k])
                    _src = self._prev_shape_src.get(_pk)
                    content += _prev_shape_line(('SQL: ' + _src) if _src else (interaction[k - 1].get('query', '') or ''))
                if getattr(self, '_lesson_bank', '') and (getattr(self, '_lesson_scope', 'all') == 'all' or k == 0):   # e208 / e215:'first' 只在首轮
                    content += _lesson_block(self._lesson_bank, db_id, interaction[k - 1]['utterance'] if k > 0 else '',
                                             turn['utterance'], self._lesson_k, getattr(self, '_lesson_steps', False),
                                             self._tindex if (getattr(self, '_lesson_retr', 'lex') == 'own' and self._trans_embed) else None)
                elif getattr(self, '_lesson_bank_follow', '') and k > 0:                          # e218:追问专用经验库
                    content += _lesson_block(self._lesson_bank_follow, db_id, interaction[k - 1]['utterance'],
                                             turn['utterance'], self._lesson_k, getattr(self, '_lesson_steps', False),
                                             bucket=getattr(self, '_lesson_follow_bucket', False),
                                             random_pick=getattr(self, '_lesson_follow_random', False))   # e225:'fixed' = 固定文本
                if getattr(self, '_lesson_ctx_bank', '') and k > 0:   # e226:追问专用反思经验
                    _pv = interaction[k - 1].get('query', '') or ''
                    _m = _re2_ctx.search(r'(?im)^\s*SQL\s*:\s*(SELECT.+)$', _pv)
                    content += _ctx_lesson_block(self._lesson_ctx_bank, db_id, interaction[k - 1]['utterance'], turn['utterance'],
                                                 _m.group(1).strip() if _m else '', self._lesson_k, getattr(self, '_lesson_ctx_keep', ''))
                if turn.get('_intent_lesson'):                      # e222:追问轮首轮化的经验块
                    content += turn['_intent_lesson']
                if _wh and k > 0:
                    content += _WITHHOLD_NOTE
                if k > 0 and turn.get('_alt'):                      # e236:池对上一轮的不同理解
                    content += turn['_alt']
                if k > 0 and turn.get('_res'):                      # e224 H:上一轮 SQL 的执行结果预览
                    content += turn['_res']
                if k > 0 and turn.get('_fb'):                       # e188:上一轮 SQL + 执行结果反馈
                    content += turn['_fb']
                msgs.append({'role': 'user', 'content': content + f'Question: {turn["utterance"]}'})
        return msgs
