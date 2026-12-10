"""e103 第二批:与"分析后生成"不同范式的候选生成。

第一批四种解题程式(标注行 / 骨架优先 / 计划分解 / 结构蓝图)本质是同一种方法 —— 一次调用里先分析再写 SQL ——
在提示词层面的四种表达,错误高度相关。这里换的是**生成过程本身**:

  evid   : 锚定执行反馈 —— 与锚点路线同一提示,历史里每个助手轮在完整输出(含 SQL)之后附上执行结果;
           不加任何"丢弃/重写"指令(第一批的执行反馈路线因该指令而整段重写、丢掉 SQL 锚点)
  link2  : 模式链接前置 —— 第 1 次调用只产出相关表/列/取值;第 2 次在该子图(+外键桥接表)上生成
  plan2  : 两步规划→SQL —— 第 1 次只规划、不写 SQL;第 2 次只看计划写 SQL
  rewrite: 问题展开 —— 第 1 次把当前问句用历史展开成自包含问句;第 2 次走单轮管线(无历史)
  edit   : 编辑式生成 —— 上一轮 SQL + 当前问句 → 最小修改

每种返回一段 response 文本,以 "SQL: ..." 行给出最终查询,供 structured_postprocess 抽取;
中间产物(链接结果 / 计划 / 展开后的问句 / 编辑说明)写在 response 里,随 trace 落盘,便于逐步归因。
"""
import json
import os
import re
from collections import deque

_THINK = re.compile(r'(?s)<think>.*?</think>')


def _chat(llm, messages, max_tokens, think):
    """与 runner._generate 相同的空响应重试(折半),但允许逐次调用指定是否展开推理。"""
    budget, resp = max_tokens, ''
    while not resp:
        try:
            resp = llm.chat(messages, max_tokens=budget, think=think)
        except RuntimeError as e:
            if 'maximum context length' in str(e) and budget > 150:
                budget = 150
                continue
            return ''
        budget //= 2
        if budget <= 200:
            break
    return _THINK.sub('', resp or '').strip()


_RWB = {}
_WORD = re.compile(r"[a-z0-9_']+")


def _toks(s):
    return {w for w in _WORD.findall((s or '').lower()) if len(w) > 2}


def _rw_bank(path):
    """e141:加载改写示例库(每条已过 gold 拒绝采样),并缓存分词。"""
    if path not in _RWB:
        rows = []
        if os.path.exists(path):
            for l in open(path, encoding='utf-8'):
                r = json.loads(l); r['_t'] = _toks(r['prev_q'] + ' ' + r['cur_q']); rows.append(r)
        _RWB[path] = rows
    return _RWB[path]


def _extract_sql(text):
    from mtsql.gen.parser import extract_sql_block   # e256:多行 SQL 等(模型无关)
    b = extract_sql_block(text)
    if b: return b
    t = (text or '').replace('```sql', '').replace('```', '')
    m = re.search(r'(?is)\b(SELECT\b.+)', t)
    return ' '.join(m.group(1).split()) if m else ''


def _compact_schema(tab_cols):
    return '\n'.join(f'{t}({", ".join(sorted(c))})' for t, c in tab_cols.items())


def _fk_close(keep, fk, max_hops=3):
    """补齐外键桥接表:任意两张保留表之间若有 ≤max_hops 的外键路径,把路径上的表一并保留。
    链接步最常漏的正是只用来连接的中间表,漏掉它 SQL 就写不出来。"""
    adj = {}
    for a, b in fk:
        adj.setdefault(a, set()).add(b)
    keep = set(keep)
    base = sorted(keep)
    for i in range(len(base)):
        for j in range(i + 1, len(base)):
            s, t = base[i], base[j]
            prev, dq, found = {s: None}, deque([s]), False
            while dq and not found:
                u = dq.popleft()
                for v in adj.get(u, ()):
                    if v not in prev:
                        prev[v] = u
                        if v == t:
                            found = True
                            break
                        dq.append(v)
            if found:
                path, v = [], t
                while v is not None:
                    path.append(v); v = prev[v]
                if len(path) - 1 <= max_hops:
                    keep |= set(path)
    return keep


# ------------------------------------------------------------------ evid
def evid(cfg, llm, prompter, state, db, q, sch):
    from mtsql.pipeline.runner import _exec_summary
    from t2sql import executor as _ex
    msgs = prompter.build(db, state.interaction(current_utterance=q))
    start = 1 + len(prompter._demos) + 1            # system + 固定示例 + 库结构 之后才是真实历史
    ci = 0
    for idx in range(start, len(msgs)):
        if msgs[idx]['role'] == 'assistant' and ci < len(state.commits):
            c = state.commits[ci]; ci += 1
            ev = _exec_summary(c.pred_sql, _ex.run(c.pred_sql or '', db)).split('\n', 1)[-1]
            msgs[idx] = {'role': 'assistant', 'content': (msgs[idx]['content'] or '').rstrip() + '\n' + ev}
    return _chat(llm, msgs, cfg.max_tokens, getattr(cfg, 'think', False))


# ------------------------------------------------------------------ link2
_LINK_SYS = ('You are a schema linker for multi-turn text-to-SQL. Given the database schema and the '
             'conversation (with the SQL used for earlier turns), identify ONLY what the LAST question needs. '
             'Use exact schema names. Favor recall: include any table or column that might be needed. '
             'Output exactly three lines and nothing else:\n'
             'TABLES: table1, table2\n'
             'COLUMNS: table1.col, table2.col\n'
             "VALUES: 'literal' -> table.col (or none)")


def link2(cfg, llm, prompter, state, db, q, sch):
    from experiments.e042_density import prune as _prune
    tab_cols, fk = sch['tab_cols'], sch['fk']
    conv = []
    for k, c in enumerate(state.commits):
        conv += [f'Q{k + 1}: {c.utterance}', f'SQL{k + 1}: {c.pred_sql}']
    user = (f'Schema:\n{_compact_schema(tab_cols)}\n\nEarlier turns:\n'
            f'{chr(10).join(conv) if conv else "(none)"}\n\nLast question: {q}')
    out = _chat(llm, [{'role': 'system', 'content': _LINK_SYS}, {'role': 'user', 'content': user}],
                400, think=False)

    def line(tag):
        m = re.search(rf'(?im)^\s*{tag}\s*:\s*(.*)$', out)
        return m.group(1).strip() if m else ''
    tl = line('TABLES').lower()
    linked = {t for t in tab_cols if re.search(rf'(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])', tl)}
    keep = set(linked)
    if state.commits:                                 # 召回兜底:上一轮 SQL 用到的表
        keep |= _prune._tables_of(state.commits[-1].pred_sql)
    keep = _fk_close({t for t in keep if t in tab_cols}, fk)
    cols, vals = line('COLUMNS'), line('VALUES')
    inter = state.interaction(current_utterance=q)
    msgs = prompter.build(db, inter, keep_tables=keep) if keep else prompter.build(db, inter)
    if getattr(cfg, 'link_hint', True):          # r8b 消融:关掉则只剪枝子图,不附列/取值提示
        hint = (f'Schema linking from a separate step (guidance): columns = {cols or "?"}; '
                f'values = {vals or "none"}\n')
        msgs[-1] = {'role': 'user', 'content': hint + msgs[-1]['content']}
    resp = _chat(llm, msgs, cfg.max_tokens, getattr(cfg, 'think', False))
    return (f'LINKED: tables={",".join(sorted(linked))}; kept={",".join(sorted(keep)) or "ALL"}; '
            f'columns={cols}; values={vals}\n{resp}')


# ------------------------------------------------------------------ plan2
_PLAN_SYS = """You PLAN, but do NOT write SQL, how to answer the CURRENT question of a multi-turn conversation over the database. Resolve every reference (these/those/them/it/there/same) using the previous turns and the SQL they used.
Output exactly these labelled lines and nothing else:
INTENT: the current question rewritten to be self-contained.
TABLES: the tables to use and every join condition (t1.col = t2.col).
FILTERS: each condition with the EXACT literal value as it appears in the data, or "none".
OPERATIONS: grouping, aggregation, ordering, limit, set operation or nesting, in order, or "none".
PROJECTION: exactly what to return (whole entity -> *; named attributes -> only those columns; "how many" -> a single COUNT).
Do not write SQL."""

_SQL_SYS = ('You write ONE SQLite query that implements the given plan exactly over the given schema. '
            'Use only the tables, joins, filters, operations and projection stated in the plan. '
            "Output a single line starting with 'SQL: '.")


# e167:答案形状先行(与 structured.py 的 e160 addendum 同一组四问),接到非结构化生成范式上;cfg.answer_shape 关闭时为空串
_SHAPE_CORE = ('settle the ANSWER SHAPE: (1) what one output row stands for (which entity, or one group per what); '
               '(2) exactly which attributes the question asks to show -- return only those; an aggregate used only '
               'for ordering or filtering is not shown unless the question asks for it; (3) whether the answer is a '
               'list, a single value, or a count; (4) the ordering and how many rows, if implied.')


def _shape(cfg, first, tail):
    if not getattr(cfg, 'answer_shape', False): return ''
    if getattr(cfg, 'answer_shape_scope', 'all') == 'followup' and first: return ''
    return '\n\nBefore ' + tail[0] + ', ' + _SHAPE_CORE + ' ' + tail[1]


# e184:独立模式提示(门控判定本链上一轮与池内其余链不一致时,不给此前各轮答案)
_WH_NOTE = ('Your answers to the previous questions are not shown because they may be wrong. Work out from the previous '
            'questions alone which of their conditions, joins and grouping still apply.\n')

def _first_lesson(cfg, state, db, q):
    """e217:plan2 / chainrw 的失败反思经验(只在 lesson_scope 允许的轮;追问轮按上一问 + 本问检索)。"""
    if not getattr(cfg, 'lesson_bank', '') or (getattr(cfg, 'lesson_scope', 'all') != 'all' and state.commits):
        return ''
    from mtsql.gen.structured import _lesson_block
    return _lesson_block(cfg.lesson_bank, db, state.commits[-1].utterance if state.commits else '', q,
                         int(getattr(cfg, 'lesson_k', 3) or 3), bool(getattr(cfg, 'lesson_steps', False)))


# e318:两步一次调用 —— 同一回复中先按五行计划、再写实现该计划的 SQL(用户要求;原 plan2 为两次调用,第二次无推理只看计划写 SQL)
_PLAN1_SYS = """You answer the CURRENT question of a multi-turn conversation over the database in two steps within this one response: first PLAN, then write the SQL that implements the plan. Resolve every reference (these/those/them/it/there/same) using the previous turns and the SQL they used.
Output exactly these labelled lines and nothing else:
INTENT: the current question rewritten to be self-contained.
TABLES: the tables to use and every join condition (t1.col = t2.col).
FILTERS: each condition with the EXACT literal value as it appears in the data, or "none".
OPERATIONS: grouping, aggregation, ordering, limit, set operation or nesting, in order, or "none".
PROJECTION: exactly what to return (whole entity -> *; named attributes -> only those columns; "how many" -> a single COUNT).
SQL: ONE SQLite query on one line that implements the plan above exactly (only the stated tables, joins, filters, operations and projection)."""


def plan2(cfg, llm, prompter, state, db, q, sch):
    ddl = _fl_db_view(cfg, prompter, db) if (getattr(cfg, 'schema_shuffle', False) or getattr(cfg, 'schema_mode', 'ddl') == 'mschema') else prompter._pm.get_db_prompt(prompter._args, db)
    _one = bool(getattr(cfg, 'plan_single_call', False))
    sysp = (_PLAN1_SYS if _one else _PLAN_SYS) + _shape(cfg, not state.commits, ('writing the plan', 'Then make OPERATIONS and PROJECTION state exactly that shape.'))
    msgs = [{'role': 'system', 'content': sysp}, {'role': 'user', 'content': 'Database schema:\n' + ddl}]
    _wh = bool(getattr(state, '_withhold', False)) and bool(state.commits)    # e184:独立模式
    _whs = bool(getattr(state, '_withhold_sql', False)) and bool(state.commits)   # e196:只撤上一轮 SQL
    for ci, c in enumerate(state.commits):
        msgs += [{'role': 'user', 'content': f'Question: {c.utterance}'}]
        if not _wh:
            if _whs and ci == len(state.commits) - 1:
                from mtsql.gen.structured import _drop_sql_line
                msgs += [{'role': 'assistant', 'content': _drop_sql_line(c.carried_text)}]
            else:
                msgs += [{'role': 'assistant', 'content': c.carried_text}]
    msgs.append({'role': 'user', 'content': (_WH_NOTE if _wh else '') + getattr(state, '_fb_note', '') + _first_lesson(cfg, state, db, q) + f'Question: {q}'})
    plan = _chat(llm, msgs, cfg.max_tokens, getattr(cfg, 'think', False))
    if _one:                                                        # e318:一次调用 —— 计划行保留为历史,SQL 取同一回复中的 SQL 行
        body = re.sub(r'(?im)^\s*SQL\s*:.*$', '', plan).strip()
        return f'{body}\nSQL: {_extract_sql(plan)}'
    plan = re.sub(r'(?im)^\s*SQL\s*:.*$', '', plan).strip()        # 规划步越界写的 SQL 一律丢弃
    out = _chat(llm, [{'role': 'system', 'content': _SQL_SYS},
                      {'role': 'user', 'content': f'Database schema:\n{ddl}\n\nPlan:\n{plan}'}],
                800, think=False)
    return f'{plan}\nSQL: {_extract_sql(out)}'


# ------------------------------------------------------------------ rewrite
_RW_SYS = ('Rewrite the LAST question of a conversation into ONE self-contained question that can be answered '
           'without seeing the conversation. Resolve every reference (these, those, them, it, there, same, their) '
           'and restore every omitted condition from the earlier turns. Keep all literal values verbatim '
           '(exact spelling and case), keep every condition that still applies, and keep exactly what is being '
           'asked for (all information vs specific attributes vs a count). Output only the rewritten question.')


def rewrite(cfg, llm, prompter, state, db, q, sch):
    ctx = []
    for k, c in enumerate(state.commits):
        m = re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', c.carried_text or '')
        ctx.append(f'Q{k + 1}: {c.utterance}' + (f'   [self-contained: {m.group(1).strip()}]' if m else ''))
    rw = q
    if ctx:
        out = _chat(llm, [{'role': 'system', 'content': _RW_SYS},
                          {'role': 'user', 'content': 'Conversation so far:\n' + '\n'.join(ctx) +
                           f'\n\nLast question: {q}\n\nSelf-contained question:'}], 300, think=False)
        out = re.sub(r'(?i)^\s*self-contained question\s*:\s*', '', out).strip()
        rw = (out.splitlines()[0].strip().strip('"') if out else '') or q
    resp = _chat(llm, prompter.build(db, [{'utterance': rw}]), cfg.max_tokens, getattr(cfg, 'think', False))
    return f'SELF-CONTAINED: {rw}\n{resp}'


# ------------------------------------------------------------------ edit
_EDIT_SYS = ('You update a SQLite query for a follow-up question in a multi-turn conversation. Given the previous '
             'questions, the SQL that answered the previous question, and the follow-up, output the updated SQL '
             'with the MINIMUM change needed: keep the tables, joins, selected columns, conditions, grouping and '
             'ordering that still apply, and change or add only what the follow-up asks. If the follow-up is an '
             'unrelated new question, write a new query.\n'
             # 与其余所有路线共用的投影约定(基准按此标注);不给则差距会混进"缺约定"而不只是"范式不同"
             'Projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") '
             'selects *; a follow-up that only filters such a query keeps *; named attributes select only those '
             'columns; "how many" returns a single COUNT.\n'
             'Output exactly two lines:\n'
             'EDIT: the change in a few words\n'
             'SQL: the full updated query on one line')


_EDIT_ANCHOR_SYS = ('You update a SQLite query for a follow-up question in a multi-turn conversation. You are given every earlier '
                    'question with the SQL that answered it, and the follow-up. First decide which earlier query the follow-up builds '
                    'on: usually the most recent one, but a follow-up can go back to an earlier query (it returns to an earlier subject, '
                    'or changes a condition that only an earlier query had), or be an unrelated new question. Then output the updated '
                    'SQL with the MINIMUM change to that query: keep the tables, joins, selected columns, conditions, grouping and '
                    'ordering that still apply, and change or add only what the follow-up asks. For an unrelated new question, write a new query.\n'
                    'Projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") '
                    'selects *; a follow-up that only filters such a query keeps *; named attributes select only those '
                    'columns; "how many" returns a single COUNT.\n'
                    'Output exactly three lines:\n'
                    'ANCHOR: the number of the earlier question whose query you update, or none\n'
                    'EDIT: the change in a few words\n'
                    'SQL: the full updated query on one line')


def _edit_anchor(cfg, llm, prompter, state, db, q, ddl):
    hist = '\n'.join(f'{k + 1}. {c.utterance}\n   SQL: {c.pred_sql or "(none)"}' for k, c in enumerate(state.commits))
    body = (f'Database schema:\n{ddl}\n\nEarlier questions and their SQL:\n{hist}\n\n' + getattr(state, '_fb_note', '') +
            f'Follow-up question: {q}')
    sysp = _EDIT_ANCHOR_SYS + _shape(cfg, False, ('writing the SQL', 'Then write the query so that its output has exactly that shape.'))
    out = _chat(llm, [{'role': 'system', 'content': sysp}, {'role': 'user', 'content': body}], cfg.max_tokens, getattr(cfg, 'think', False))
    am = re.search(r'(?im)^\s*ANCHOR\s*:\s*(.+)$', out or ''); em = re.search(r'(?im)^\s*EDIT\s*:\s*(.+)$', out or '')
    return f'ANCHOR: {am.group(1).strip() if am else ""}\nEDIT: {em.group(1).strip() if em else ""}\nSQL: {_extract_sql(out)}'


def edit(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    if getattr(cfg, 'edit_anchor', False) and state.commits and not getattr(state, '_withhold', False):
        return _edit_anchor(cfg, llm, prompter, state, db, q, ddl)
    prevq = '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) or '(none)'
    prev_sql = state.commits[-1].pred_sql if state.commits else ''
    if getattr(state, '_withhold', False) and state.commits:        # e184:独立模式
        prev_txt = '(not shown because it may be wrong - write the full query for the follow-up from the questions)'
    else:
        prev_txt = prev_sql or "(none - this is the first question; write a new query)"
    body = (f'Database schema:\n{ddl}\n\nPrevious questions:\n{prevq}\n\n'
            f'Previous SQL: {prev_txt}\n\n' + getattr(state, '_fb_note', '') +
            f'Follow-up question: {q}')
    sysp = _EDIT_SYS + _shape(cfg, not state.commits, ('writing the SQL', 'Then write the query so that its output has exactly that shape.'))
    out = _chat(llm, [{'role': 'system', 'content': sysp}, {'role': 'user', 'content': body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    em = re.search(r'(?im)^\s*EDIT\s*:\s*(.+)$', out or '')
    return f'EDIT: {em.group(1).strip() if em else ""}\nSQL: {_extract_sql(out)}'


# ------------------------------------------------------------------ chainrw(e132:链式自足改写)
# 历史只保留"上一轮已改写成自足问句的那一句"(可选再加上一轮 SQL);每一轮先把当前问题改写成不依赖历史的
# 自足问句,再据此写 SQL。历史长度恒定、不随轮数累积,也不含任何推理链。
_CRW_SYS = (
    'You answer the questions of a multi-turn conversation about a database, one turn at a time. '
    'The earlier conversation is NOT shown to you. Instead you receive the PREVIOUS question already rewritten '
    'as a self-contained question{sql_note}, followed by the CURRENT question.\n'
    'Step 1 - rewrite the CURRENT question into ONE self-contained question that a reader could answer without '
    'seeing any earlier turn: resolve every reference (these, those, them, it, there, same, their, of these, which '
    'one); carry over every condition of the previous question that still applies; drop a previous condition only '
    'when the current question replaces or removes it; keep literal values verbatim (exact spelling and case); and '
    'keep exactly what is being asked for (all information vs specific attributes vs a count vs an order). If the '
    'current question starts an unrelated new topic, keep it as it is. On the first turn there is no previous '
    'question: the self-contained question is the question itself.\n'
    'Step 2 - write one SQLite query that answers the self-contained question.\n'
    # 与其余所有路线共用的投影约定(基准按此标注)
    'Projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") selects *; a '
    'follow-up that only filters such a query keeps *; named attributes select only those columns; "how many" '
    'returns a single COUNT.\n'
    'Example. Previous question (self-contained): Which singers are from France?\n'
    'Current question: How many of them are older than 30?\n'
    'SELF-CONTAINED: How many singers from France are older than 30?\n'
    "SQL: SELECT COUNT(*) FROM singer WHERE Country = 'France' AND Age > 30\n"
    'Output exactly two lines:\n'
    'SELF-CONTAINED: the self-contained question\n'
    'SQL: the query on one line')

_CRW_CHECK = (
    '\nWhen a list of "Parts of the previous query" is given, first output one KEEP line that decides every listed '
    'part, e.g. "KEEP: condition Country = \'France\' -> keep; ordering ORDER BY Age -> drop (replaced)". '
    'A part is dropped ONLY when the current question replaces or cancels it. Every kept part must appear '
    'explicitly in the self-contained question (name the filter, the ordering, the grouping, the projection), '
    'never as "these" or "them". Then output SELF-CONTAINED and SQL.\n'
    'Output exactly three lines: KEEP: ... / SELF-CONTAINED: ... / SQL: ...')


def _sql_parts(sql_text):
    """e135:把上一轮 SQL 拆成可勾选的部件(条件 / 投影 / 分组 / 排序),给改写步当清单。"""
    try:
        import sqlglot
        from sqlglot import exp
        a = sqlglot.parse_one(sql_text, read='sqlite')
    except Exception:
        return []
    out = []
    w = a.args.get('where')
    if w:
        xs = w.this.flatten() if isinstance(w.this, exp.And) else [w.this]
        for x in xs:
            out.append(('condition', x.sql()))
    sel = a.args.get('expressions') or []
    if sel:
        out.append(('projection', ', '.join(e.sql() for e in sel)))
    if a.args.get('group'):
        out.append(('grouping', ', '.join(e.sql() for e in a.args['group'].expressions)))
    if a.args.get('order'):
        out.append(('ordering', a.args['order'].sql()))
    if a.args.get('limit'):
        out.append(('limit', a.args['limit'].sql()))
    return out


def chainrw(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    with_sql = bool(getattr(cfg, 'chainrw_prev_sql', False))
    sysmsg = _CRW_SYS.format(sql_note=' (and the SQL that answered it)' if with_sql else '')
    if getattr(cfg, 'chainrw_checklist', False):
        sysmsg += _CRW_CHECK
    sysmsg += _shape(cfg, not state.commits, ('writing the SQL', 'Then write the query so that its output has exactly that shape.'))
    _wh = bool(getattr(state, '_withhold', False)) and bool(state.commits)    # e184:独立模式
    if getattr(state, '_withhold_sql', False):
        with_sql = False                                       # e196:只撤上一轮 SQL,保留上一轮自足改写
    if _wh:
        with_sql = False
        prev_sc = ' '.join(c.utterance for c in state.commits)
        body = (f'Database schema:\n{ddl}\n\nPrevious questions as asked (the earlier rewrite and SQL are not shown '
                f'because they may be wrong): {prev_sc}\n')
        body += f'\nCurrent question: {q}'
    elif state.commits:
        last = state.commits[-1]
        m = re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', last.carried_text or '')
        prev_sc = (m.group(1).strip() if m else '') or last.utterance
        body = f'Database schema:\n{ddl}\n\nPrevious question (self-contained): {prev_sc}\n'
        if with_sql:
            body += f'Previous SQL: {last.pred_sql or "(none)"}\n'
        if getattr(cfg, 'chainrw_checklist', False):
            parts = _sql_parts(last.pred_sql or '')
            if parts:
                body += ('Parts of the previous query (decide KEEP or DROP for each, and make every KEPT part '
                         'explicit in your rewritten question):\n'
                         + '\n'.join(f'  - {k}: {v}' for k, v in parts) + '\n')
        body += getattr(state, '_fb_note', '')                  # e188:上一轮 SQL + 执行结果反馈
        body += f'\nCurrent question: {q}'
    else:
        prev_sc = ''
        body = f'Database schema:\n{ddl}\n\nPrevious question (self-contained): (none - this is the first turn)\n\n' + \
            _first_lesson(cfg, state, db, q) + f'Current question: {q}'
    demos = ''
    bank = getattr(cfg, 'chainrw_rwdemos', '')
    if bank:                                   # e141:训练集挖出的"改写示例"(两步都示范)
        B = _rw_bank(bank)
        from mtsql.planning.transition import _TLS as _T
        _ex = getattr(_T, 'exclude_db', None) or getattr(_T, 'partition', None)   # e147 同库排除 / e272 分组
        if _ex:
            from mtsql.planning.transition import keep_db as _kd
            B = [r for r in B if _kd(r.get('db'))]
        if B and state.commits:
            key = _toks(prev_sc + ' ' + q)
            k = int(getattr(cfg, 'transition_k', 4) or 4)
            top = sorted(B, key=lambda r: -len(key & r['_t']) / max(len(key | r['_t']), 1))[:k]
            demos = 'Examples of how to rewrite a follow-up into a self-contained question and answer it:\n\n' + \
                '\n'.join(f'Previous question (self-contained): {r["prev_q"]}\nPrevious SQL: {r["prev_sql"]}\n'
                          f'Follow-up: {r["cur_q"]}\nSELF-CONTAINED: {r["sc"]}\nSQL: {r["gold"]}\n' for r in top) + '\n'
    elif getattr(cfg, 'chainrw_demos', False) and getattr(prompter, '_tindex', None) is not None:
        # e133:一次调用内也给检索示例。改写后的问题是"单轮问题",所以用首轮池的单轮示例
        # (检索查询 = 上一轮自足问句 + 当前问句,近似改写后的自足问句);首轮直接用当前问句。
        from mtsql.planning.transition import render_demos
        q_for_retr = q if not state.commits else f'{prev_sc} {q}'
        ex = prompter._tindex.retrieve_first(q_for_retr, getattr(cfg, 'transition_k', 6),
                                             form_bonus=getattr(cfg, 'transition_formbonus', 0.0),
                                             embed=getattr(cfg, 'transition_embed', False))
        demos = render_demos(ex, with_reasoning=False, single_turn=True)
    out = _chat(llm, [{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': demos + body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    sm = re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', out or '')
    sc = (sm.group(1).strip() if sm else '') or q
    return f'SELF-CONTAINED: {sc}\nSQL: {_extract_sql(out)}'



# ------------------------------------------------------------------ opsfirst(e175:先定操作)
# 用户方案:先讲明 train gold 中出现的 SQL 成分(原材料)与用法(问句 -> gold SQL 示例),模型先逐项决定当前问句需要哪些成分、
# 由问句中哪些词触发,再从库结构定对象(表/列/取值),最后写 SQL。与"答案形状先行"(先定实体)互补:这里先定操作。
_OPS_SYS = ('You write one SQLite query for the CURRENT question of a multi-turn conversation over a database.\n'
            'Work in three steps and output exactly these labelled lines:\n'
            'OPERATIONS: go through the SQL building blocks listed below and name every block the current question needs, '
            'each with the words of the question that call for it (e.g. "COUNT <- how many; WHERE = <- in France"). For a '
            'follow-up, decide the blocks of the WHOLE query the current question asks for, taking the earlier questions '
            'and the previous SQL into account.\n'
            'OBJECTS: the tables, columns and literal values from the schema that fill those blocks, and the join path if needed.\n'
            'SQL: the full query on one line.\n\n')
_OPS_INV = {}


def opsfirst(cfg, llm, prompter, state, db, q, sch):
    path = getattr(cfg, 'opsfirst_inventory', '')
    if path not in _OPS_INV:
        _OPS_INV[path] = open(path, encoding='utf-8').read() if path else ''
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    prevq = '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) or '(none - this is the first question)'
    prev_sql = state.commits[-1].pred_sql if state.commits else ''
    body = (f'Database schema:\n{ddl}\n\nEarlier questions:\n{prevq}\n\n'
            f'Previous SQL: {prev_sql or "(none)"}\n\nCurrent question: {q}')
    out = _chat(llm, [{'role': 'system', 'content': _OPS_SYS + _OPS_INV[path]}, {'role': 'user', 'content': body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    om = re.search(r'(?im)^\s*OPERATIONS\s*:\s*(.+)$', out or '')
    return f'OPERATIONS: {om.group(1).strip() if om else ""}\nSQL: {_extract_sql(out)}'


# ------------------------------------------------------------------ opfirst(e176:先定操作 + SQL 成分目录)
# 用户方案:先讲明 train gold 里有哪些 SQL 成分(原材料)、各自的用法(典型措辞 + 另一库上的问句→gold SQL 示例),
# 让模型先把问句翻译成"操作(作用对象)"序列(自然语言与 SQL 之间的中间表示,对象取自库结构),再写 SQL。
# 追问轮给上一轮的操作序列与 SQL,从上一轮操作出发只改本轮要求的部分。目录由 e176_op_first/build_catalog.py 从 train gold 挖出。
_OPF_SYS = (
    'You translate the CURRENT question of a multi-turn conversation about a database into one SQLite query.\n'
    'A catalog of the SQL operations used in this benchmark is given: what each operation does, the wording that '
    'typically calls for it, and a solved example from another database. Use it as reference material, not as a checklist.\n'
    'Work in two steps:\n'
    '1. OPS: translate the question into the operations it needs, in order, each applied to concrete schema objects '
    '(tables and columns from the schema; values exactly as they appear in the data). For a follow-up question, start '
    'from the previous operations: keep every operation that still applies and change or add only what the current '
    'question asks.\n'
    '2. SQL: write the query that implements exactly these operations.\n'
    'Projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") selects *; a '
    'follow-up that only filters such a query keeps *; named attributes select only those columns; "how many" '
    'returns a single COUNT.\n'
    'Output exactly two lines:\n'
    'OPS: operation(objects); operation(objects); ... e.g. JOIN(singer, concert ON singer.Singer_ID = concert.Singer_ID); '
    'WHERE(concert.Year = 2014); GROUP BY(singer.Name); SELECT(singer.Name, COUNT(*))\n'
    'SQL: the full query on one line')
_OPF_CAT = {}
# e178-A5:追问轮格式示例不再把计数放进 SELECT(A3/A4 的示例 `SELECT(singer.Name, COUNT(*))` 诱导多放排序用聚合)
_OPF_EX_OLD = 'GROUP BY(singer.Name); SELECT(singer.Name, COUNT(*))'
_OPF_EX_NEW = ('GROUP BY(singer.Singer_ID); ORDER BY(COUNT(*) DESC); LIMIT(1); SELECT(singer.Name)   '
               '(the count is used only for ordering, so it is not selected)')
_OPF_EXC_OLD = 'GROUP BY(singer.Name) <- "each singer"; SELECT(singer.Name, COUNT(*)) <- "names and how many"'
_OPF_EXC_NEW = ('GROUP BY(singer.Singer_ID) <- "each singer"; ORDER BY(COUNT(*) DESC) <- "the most concerts"; '
                'LIMIT(1) <- "the most"; SELECT(singer.Name) <- "which singer"   (the count is used only for ordering, so it is not selected)')
# e179-A6(用户):删掉继承提醒,改为"上一轮 SQL 仅供写法参考;其操作成分与当前问句矛盾时忽略它、重新推导整条查询"
_OPF_KEEP_SENT = ('Keep the conditions, joins and grouping of the earlier questions that still apply unless the current '
    'question replaces them.')
_OPF_REF_SENT = ('The previous SQL is given only as a reference for how to write the query (which tables, columns, joins and '
    'values to use); if its operations contradict the current question, ignore it and re-derive the whole query.')
# e179-A6b:按"操作成分 / 实现细节"拆分——追问只给上一轮用到的表、连接、条件、列(实现细节),不给上一轮 SQL 与操作序列
_OPF_OBJ_FOLLOW = ('For a follow-up question, the previous query itself is NOT shown; only the schema objects it used (tables, '
    'joins, conditions, columns) are listed as a writing reference. Decide from the earlier questions and the current question '
    'which operations the WHOLE query needs (grouping, ordering, limits, aggregates, set operations, nesting) and which of '
    'those conditions still apply.')


_OPF_POOL = {}
_OPF_SIGC = {}


def _opf_sig(sql, db_file):
    """执行签名:列按取值多重集排序(列置换不变)、行排序;报错返回 None。"""
    key = (sql, db_file)
    if key not in _OPF_SIGC:
        from mtsql.execution import executor
        r = executor.run(sql or '', db_file)
        if r.status != 'ok': _OPF_SIGC[key] = None
        elif not r.rows: _OPF_SIGC[key] = ()
        else:
            cols = sorted(zip(*r.rows), key=lambda c: sorted(map(repr, c)))
            _OPF_SIGC[key] = tuple(sorted(map(repr, zip(*cols))))
    return _OPF_SIGC[key]


def _opf_gate_anchor(cfg, state, db):
    """e179-A7:上一轮与本链答案相同的池内链数 ≥ θ → True(给上一轮操作与 SQL);否则 False(独立模式)。"""
    path = getattr(cfg, 'opfirst_gate_pool', '')
    if path not in _OPF_POOL:
        import json as _json
        _OPF_POOL[path] = _json.load(open(path, encoding='utf-8'))
    key = db + '\x1f' + '\x1f'.join(c.utterance for c in state.commits)
    pool = _OPF_POOL[path].get(key)
    if pool is None:
        return True, -1
    from mtsql.common import db_path
    f = db_path(cfg.dataset, db)
    own = _opf_sig(state.commits[-1].pred_sql, f)
    n = sum(own is not None and _opf_sig(s, f) == own for s in pool)
    return n >= int(getattr(cfg, 'opfirst_gate_theta', 2)), n


def _prev_objects(sql):
    """e179-A6b:上一轮 SQL 的实现细节(AST):表、连接条件、WHERE 条件、被引用的列;不含分组/排序/条数/聚合/集合运算/嵌套。"""
    try:
        import sqlglot
        from sqlglot import exp
        t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception:
        return ''
    if t is None:
        return ''
    tabs = sorted({x.name + (f' AS {x.alias}' if x.alias and x.alias.lower() != x.name.lower() else '') for x in t.find_all(exp.Table)})
    joins = [j.args['on'].sql() for j in t.find_all(exp.Join) if j.args.get('on') is not None]
    conds = []
    for w in t.find_all(exp.Where):
        x = w.this
        for c in (x.flatten() if isinstance(x, exp.And) else [x]):
            if not c.find(exp.Select):
                conds.append(c.sql())
    cols = sorted({c.sql() for c in t.find_all(exp.Column)})
    out = f'tables=[{", ".join(tabs)}]'
    if joins: out += f'; joins=[{"; ".join(joins)}]'
    if conds: out += f'; conditions=[{"; ".join(conds)}]'
    if cols: out += f'; columns=[{", ".join(cols)}]'
    return out


# e178-A5i:追问轮更独立——不给上一轮操作与 SQL,只给此前问句,从问句判断哪些条件仍适用(借鉴纯自然语言链)
_OPF_NL_FOLLOW = ('For a follow-up question, the previous queries are NOT shown: work out from the earlier questions which '
    'of their conditions, joins and grouping still apply, and decide the operations of the WHOLE query the current question asks for.')
# e176-A1:在 OPS 每一项后标出触发它的问句措辞(并行会话 B 的"成分 ← 措辞"对应)
_OPF_CUE_FMT = ('Output exactly two lines:\n'
    'OPS: operation(objects) <- "the words of the question that call for it"; ... e.g. '
    'JOIN(singer, concert ON singer.Singer_ID = concert.Singer_ID) <- "singers who performed"; WHERE(concert.Year = 2014) <- "in 2014"; '
    'GROUP BY(singer.Name) <- "each singer"; SELECT(singer.Name, COUNT(*)) <- "names and how many"\n'
    'SQL: the full query on one line')


# e176-A3:追问轮综合改进(首轮与 A1 逐字相同)。指令改为 B 的"确定整条查询"(不是最小改动),上一轮操作只作参考;
# 目录保留 A1 每个成分的示例,另加 A2 挖出的"追问中新引入成分"的触发短语。
_OPF_FOLLOW_OLD = ('For a follow-up question, start '
    'from the previous operations: keep every operation that still applies and change or add only what the current '
    'question asks.')
_OPF_FOLLOW_NEW = ('For a follow-up question, decide the operations of the WHOLE '
    'query the current question asks for, taking the earlier questions and the previous SQL into account; the previous '
    'operations are given only as a reference.')


def _opf_follow_triggers(path):
    if path not in _OPF_CAT:
        import json as _json
        _OPF_CAT[path] = _json.load(open(path, encoding='utf-8'))
    out = ['In FOLLOW-UP questions, these operations are typically newly introduced by the following wording:']
    C = _OPF_CAT[path]
    if isinstance(C, dict) and 'followup' in C:
        for c in C['followup']:
            out.append(f"- {c['comp']}: {', '.join(c['cues'])}")
    else:                                   # e177:按精度筛过的 {成分: [短语]}
        _en = {'嵌套子查询': 'NESTED IN (SELECT ...)', '与子查询比较': 'COMPARE WITH SUBQUERY', 'NOT IN/EXISTS': 'NOT IN (SELECT ...)'}
        for k, v in C.items():
            out.append(f"- {_en.get(k, k)}: {', '.join(v)}")
    return '\n'.join(out)


# e177-A4:追问轮再加"答案形状"(只用于排序/过滤的聚合不入 SELECT)与继承提醒;首轮不变
_OPF_FOLLOW_V4_ADD = (' Keep the conditions, joins and grouping of the earlier questions that still apply unless the current '
    'question replaces them. Before writing the SQL, settle the ANSWER SHAPE: (1) what one output row stands for (which entity, '
    'or one group per what); (2) exactly which attributes the question asks to show -- return only those; an aggregate used '
    'only for ordering or filtering is not shown unless the question asks for it; (3) whether the answer is a list, a single '
    'value, or a count; (4) the ordering and how many rows, if implied.')


def _opf_catalog_v2(cat, db, first):
    """e176-A2(用户第 2 点):首轮 = 成分用法 + 首轮触发短语 + 贪心覆盖多成分的示例(互不重复、排除当前库);
    追问 = 成分用法 + 追问中新引入成分的触发短语(不给示例)。"""
    from mtsql.planning.transition import _TLS as _T
    ex_db = getattr(_T, 'exclude_db', None)
    out = ['SQL operations used in this benchmark (mined from the training data):']
    for c in cat['first']:
        line = f"- {c['comp']}: {c['usage']}."
        if first and c.get('cues'):
            line += f" Typical wording: {', '.join(c['cues'])}."
        out.append(line)
    if first:
        need = {c['key'] for c in cat['first']}; picked = []
        pool = [e for e in cat['examples'] if e['db'] not in (db, ex_db)]
        while need and len(picked) < 8:
            best = max(pool, key=lambda e: (len(need & set(e['comps'])), -len(e['sql'])), default=None)
            if best is None or not (need & set(best['comps'])): break
            picked.append(best); need -= set(best['comps']); pool = [e for e in pool if e['db'] != best['db']]
        out.append('\nSolved examples from other databases (each shows several operations):')
        for e in picked:
            _en = {'嵌套子查询': 'NESTED IN (SELECT ...)', '与子查询比较': 'COMPARE WITH SUBQUERY', 'NOT IN/EXISTS': 'NOT IN (SELECT ...)'}
            out.append(f"  Q: {e['q']}\n  SQL: {e['sql']}\n  operations: {', '.join(_en.get(x, x) for x in e['comps'])}")
    else:
        out.append('\nIn FOLLOW-UP questions, these operations are typically newly introduced by the following wording:')
        for c in cat['followup']:
            out.append(f"- {c['comp']}: {', '.join(c['cues'])}")
    return '\n'.join(out)



def _opf_catalog(path, db):
    if path not in _OPF_CAT:
        import json as _json
        _OPF_CAT[path] = _json.load(open(path, encoding='utf-8'))
    from mtsql.planning.transition import _TLS as _T
    ex_db = getattr(_T, 'exclude_db', None)
    out = ['SQL operation catalog (mined from the training data):']
    for c in _OPF_CAT[path]:
        line = f"- {c['comp']}: {c['usage']}."
        if c.get('cues'):
            line += f" Typical wording: {', '.join(c['cues'])}."
        e = next((e for e in c.get('examples', []) if e['db'] not in (db, ex_db)), None)
        if e:
            line += f"\n    e.g. Q: {e['q']}\n         SQL: {e['sql']}"
        out.append(line)
    return '\n'.join(out)


def opfirst(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    _cp = getattr(cfg, 'opfirst_catalog', 'src/experiments/e176_op_first/catalog.json')
    if _cp not in _OPF_CAT:
        import json as _json
        _OPF_CAT[_cp] = _json.load(open(_cp, encoding='utf-8'))
    cat = (_opf_catalog_v2(_OPF_CAT[_cp], db, not state.commits) if isinstance(_OPF_CAT[_cp], dict)
           else _opf_catalog(_cp, db))
    body = f'Database schema:\n{ddl}\n\n{cat}\n\n'
    _a3 = bool(getattr(cfg, 'opfirst_follow_v3', False)) and bool(state.commits)
    if _a3:
        body += _opf_follow_triggers(getattr(cfg, 'opfirst_follow_catalog', 'src/experiments/e176_op_first/catalog_v2.json')) + '\n\n'
    _nl = bool(getattr(cfg, 'opfirst_nl_follow', False)) and bool(state.commits)
    _gate_n = None
    if getattr(cfg, 'opfirst_gate_pool', '') and state.commits:       # e179-A7:按上一轮池内一致数切换锚定 / 独立
        _anchor, _gate_n = _opf_gate_anchor(cfg, state, db)
        _nl = not _anchor
    _obj = bool(getattr(cfg, 'opfirst_prev_objects', False)) and bool(state.commits)
    if state.commits and _obj:
        body += 'Previous questions:\n' + '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) + '\n'
        body += f'Schema objects used by the previous query (reference only): {_prev_objects(state.commits[-1].pred_sql)}\n\n'
    elif state.commits and _nl:
        body += 'Previous questions:\n' + '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) + '\n\n'
    elif state.commits:
        body += 'Previous questions:\n' + '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) + '\n'
        last = state.commits[-1]
        m = re.search(r'(?im)^\s*OPS\s*:\s*(.+)$', last.carried_text or '')
        if m:
            body += f'Previous operations: {m.group(1).strip()}\n'
        body += f'Previous SQL: {last.pred_sql or "(none)"}\n\n'
        body += getattr(state, '_fb_note', '')                  # e190:锚定时才给执行反馈(独立模式不给)
    else:
        body += 'This is the first question of the conversation.\n\n'
    if getattr(cfg, 'lesson_bank', '') and (getattr(cfg, 'lesson_scope', 'all') == 'all' or not state.commits):   # e214 / e217
        from mtsql.gen.structured import _lesson_block
        body += _lesson_block(cfg.lesson_bank, db, state.commits[-1].utterance if state.commits else '', q,
                              int(getattr(cfg, 'lesson_k', 3) or 3), bool(getattr(cfg, 'lesson_steps', False)))
    body += f'Current question: {q}'
    sysp = _OPF_SYS
    if getattr(cfg, 'opfirst_cue', False):
        sysp = _OPF_SYS[:_OPF_SYS.index('Output exactly two lines:')] + _OPF_CUE_FMT
    if _a3:
        assert _OPF_FOLLOW_OLD in sysp
        sysp = sysp.replace(_OPF_FOLLOW_OLD, _OPF_FOLLOW_NEW + (_OPF_FOLLOW_V4_ADD if getattr(cfg, 'opfirst_follow_v4', False) else ''))
        if _nl:
            sysp = sysp.replace(_OPF_FOLLOW_NEW, _OPF_NL_FOLLOW)
        if _obj:
            sysp = sysp.replace(_OPF_FOLLOW_NEW, _OPF_OBJ_FOLLOW).replace(_OPF_KEEP_SENT, '')
        if getattr(cfg, 'opfirst_ref_only', False):
            assert _OPF_KEEP_SENT in sysp
            sysp = sysp.replace(_OPF_KEEP_SENT, _OPF_REF_SENT)
    if state.commits and getattr(cfg, 'opfirst_fmt_v5', False):
        assert _OPF_EX_OLD in sysp or _OPF_EXC_OLD in sysp
        sysp = sysp.replace(_OPF_EXC_OLD, _OPF_EXC_NEW).replace(_OPF_EX_OLD, _OPF_EX_NEW)
    out = _chat(llm, [{'role': 'system', 'content': sysp}, {'role': 'user', 'content': body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    om = re.search(r'(?im)^\s*OPS\s*:\s*(.+)$', out or '')
    gate = f'GATE: {_gate_n} {"independent" if _nl else "anchor"}\n' if _gate_n is not None else ''
    _fbk = getattr(state, '_fb_note', '')
    fbl = ('FB: ' + ('error' if 'failed with' in _fbk else 'empty' if 'no rows' in _fbk else 'repair') + ('' if (state.commits and not _nl and not _obj) else ' (not shown)') + '\n') if _fbk else ''
    return f'{gate}{fbl}OPS: {om.group(1).strip() if om else ""}\nSQL: {_extract_sql(out)}'

# ------------------------------------------------------------------ resfirst(e200:结果先行,用户第 2(3) 点 + e198 错误驱动 A / C 类)
# 先决定"正确答案表长什么样"(列、各字面值落在哪一列、一两行真实示例),再写产出这张表的 SQL;
# 引入库内容(含问句取值的真实行)作新信息源,把投影 / 答案形式决定提前。
_RF_SYS = (
    'You answer the CURRENT question of a multi-turn conversation over a SQLite database. First decide what the correct '
    'answer table must look like, then write the SQL that produces exactly that table.\n'
    'Output exactly these labelled lines and nothing else:\n'
    'RESULT COLUMNS: the columns of the answer table, in order, each as table.column or as an aggregate such as COUNT(*) or '
    'AVG(table.column). Include only what the question asks to see:\n'
    '  - a count, maximum, average etc. that is only used to choose, filter or sort rows is NOT a result column unless the '
    'question asks to show it;\n'
    '  - "which X" / "what X" asks for X itself: give X (its name or the column the question names), not extra attributes;\n'
    '  - a column used only for sorting is not a result column unless asked;\n'
    '  - a follow-up that does not ask for different columns keeps the previous answer\'s columns;\n'
    '  - questions asking for all information / all records show every column (*).\n'
    'VALUE CHECK: for each literal value in the conversation that the query must use (names, codes, categories, dates), the '
    'table.column that really contains it, judged from the database rows shown; and for "the number of ..." whether a column '
    'already stores that number or it must be counted, and from which table. Write "none" if nothing applies.\n'
    'EXAMPLE ROWS: one or two rows of the answer table using real values from the database rows shown, or "unknown".\n'
    'SQL: one SQLite query whose output is exactly that table.')


def _rf_rows(dataset, db, text, max_vals=6):
    """含问句取值的真实行:值 -> 表.列(取值索引),再各取 2 行整行。"""
    import sqlite3
    from mtsql.gen.structured import _vh_index, _VH_STOP
    from mtsql.common import db_path
    idx = _vh_index(dataset, db)
    if not idx: return ''
    cands = [m.strip() for m in re.findall(r'["“‘\'](.+?)["”’\']', text)]
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-\.&/']*", text)
    for n in (4, 3, 2, 1):
        for i in range(len(toks) - n + 1):
            g = ' '.join(toks[i:i + n])
            if n == 1 and (len(g) < 3 or g.lower() in _VH_STOP or not (g[0].isupper() or any(ch.isdigit() for ch in g))): continue
            cands.append(g)
    seen, out = set(), []
    try:
        con = sqlite3.connect(f'file:{db_path(dataset, db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
    except Exception:
        return ''
    for c in cands:
        k = c.lower().strip(" .?!,'")
        if not k or k in seen or k not in idx or any(k in s_ and k != s_ for s_ in seen): continue
        seen.add(k)
        for tc in [x for x in sorted(idx[k]) if not x.lower().startswith('sqlite_')][:2]:
            t, col = tc.split('.', 1)
            try:
                cur = con.execute(f'SELECT * FROM "{t}" WHERE "{col}" = ? COLLATE NOCASE LIMIT 2', (c.strip(' .?!,'),))
                cols = [d[0] for d in cur.description]; rows = cur.fetchall()
            except Exception:
                continue
            if rows:
                out.append(f"'{c.strip(' .?!,')}' found in {tc}; rows of {t} ({', '.join(cols)}): " +
                           ' | '.join('(' + ', '.join(str(v) for v in r) + ')' for r in rows))
        if len(out) >= max_vals: break
    con.close()
    return ('Database rows containing values mentioned in the conversation:\n' + '\n'.join(out) + '\n\n') if out else ''


def resfirst(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    allq = ' '.join([c.utterance for c in state.commits] + [q])
    body = f'Database schema (with sample rows):\n{ddl}\n\n' + _rf_rows(cfg.dataset, db, allq)
    _wh = bool(getattr(state, '_withhold', False)) and bool(state.commits)
    if state.commits:
        body += 'Previous questions:\n' + '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) + '\n'
        if not _wh:
            last = state.commits[-1]
            m = re.search(r'(?im)^\s*RESULT COLUMNS\s*:\s*(.+)$', last.carried_text or '')
            if m: body += f'Previous answer columns: {m.group(1).strip()}\n'
            if not getattr(state, '_withhold_sql', False):
                body += f'Previous SQL: {last.pred_sql or "(none)"}\n'
        body += '\n' + getattr(state, '_fb_note', '')
    else:
        body += 'This is the first question of the conversation.\n\n'
    body += f'Current question: {q}'
    out = _chat(llm, [{'role': 'system', 'content': _RF_SYS}, {'role': 'user', 'content': body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    txt = re.sub(r'(?s)<think>.*?</think>', '', out or '')
    g = lambda lab: (re.search(rf'(?im)^\s*{lab}\s*:\s*(.+)$', txt) or [None, ''])[1].strip()
    return f'RESULT COLUMNS: {g("RESULT COLUMNS")}\nVALUE CHECK: {g("VALUE CHECK")}\nEXAMPLE ROWS: {g("EXAMPLE ROWS")}\nSQL: {_extract_sql(out)}'

# ------------------------------------------------------------------ stcomp(e201:状态编译,用户第 2(1) 点 + e198 错误驱动 B / A 类)
# 模型只维护显式对话状态(JSON),每轮写出相对上一轮状态的变化与更新后的状态;SQL 由确定性编译器(state_compile)生成。
_SC_SYS = (
    'You track the state of a multi-turn conversation in which a user queries a SQLite database. You never write SQL. '
    'For the CURRENT question, output the query STATE as one line of JSON; a compiler turns it into SQL (it finds the joins '
    'between the tables you use by itself).\n'
    'STATE fields: "select" (list of "table.column", "*", "table.*" or aggregates like "COUNT(*)", "AVG(table.column)"), '
    '"distinct" (true/false), "where" (list of conditions, all must hold), "group_by" (list of "table.column"), '
    '"having" (list of {"expr": aggregate, "op": ..., "value": ...}), "order_by" (list of {"expr": ..., "dir": "ASC"|"DESC"}), '
    '"limit" (number), "tables" (extra tables that must be joined even if no column of them is selected), '
    '"set_op" ({"op": "EXCEPT"|"INTERSECT"|"UNION", "query": STATE}).\n'
    'A condition is {"col": "table.column", "op": one of = != > < >= <= LIKE "NOT LIKE" IN "NOT IN" BETWEEN "IS NULL" "IS NOT NULL", '
    '"value": a number, a string, a list, or {"query": STATE} for a subquery}, or {"or": [conditions]}.\n'
    'Rules: always write columns as table.column; use the exact table and column names of the schema and values exactly as stored (see the database rows shown); '
    '"select" holds only what the question asks to see - a count or extreme value used only to choose or sort rows goes in '
    '"order_by"/"having", not in "select"; but for "for each X" / "per X" / "each X" questions "select" lists X (its name or id) '
    'together with the statistic; for a follow-up, start from the previous STATE, copy everything that still applies '
    'and change only what the question changes ("how about X" replaces the matching condition; "of these"/"among them" keeps '
    'the previous conditions and adds the new one; a new request for different columns changes only "select").\n'
    'Output exactly two lines:\nCHANGE: what this question keeps, replaces, adds or removes relative to the previous state '
    '(or "new" for the first question)\nSTATE: {...}\n\n'
    'Example (tables singer(singer_id, name, country, age), concert(concert_id, concert_name, year), '
    'singer_in_concert(concert_id, singer_id)):\n'
    'Q1: Which singers are older than 30?\nCHANGE: new\nSTATE: {"select": ["singer.name"], "where": [{"col": "singer.age", "op": ">", "value": 30}]}\n'
    'Q2: How many of them are from France?\nCHANGE: keep age > 30; add country = France; the answer becomes a count\n'
    'STATE: {"select": ["COUNT(*)"], "where": [{"col": "singer.age", "op": ">", "value": 30}, {"col": "singer.country", "op": "=", "value": "France"}]}\n'
    'Q3: Which concerts did they perform in?\nCHANGE: keep both conditions; select concert names instead of the count\n'
    'STATE: {"select": ["concert.concert_name"], "distinct": true, "tables": ["singer_in_concert"], "where": [{"col": "singer.age", "op": ">", "value": 30}, {"col": "singer.country", "op": "=", "value": "France"}]}\n'
    'Q4: Which country has the most singers?\nCHANGE: new\n'
    'STATE: {"select": ["singer.country"], "group_by": ["singer.country"], "order_by": [{"expr": "COUNT(*)", "dir": "DESC"}], "limit": 1}\n'
    'Q5: Which singers never performed in a concert?\nCHANGE: new\n'
    'STATE: {"select": ["singer.name"], "where": [{"col": "singer.singer_id", "op": "NOT IN", "value": {"query": {"select": ["singer_in_concert.singer_id"]}}}]}')


_SC3_SYS = (
    'You track the state of a multi-turn conversation in which a user queries a SQLite database. You never write SQL. '
    'For the CURRENT question, output the query STATE as one line of JSON; a compiler turns it into SQL exactly as you specify.\n'
    'STATE fields: "from" (list of {"table": ..., "as": alias} - every table the query uses; give the same table two aliases when it '
    'plays two roles, e.g. employee and manager), "joins" (list of {"left": "alias.column", "right": "alias.column"} - the join '
    'conditions connecting all tables in "from"; check the foreign keys and sample rows to pick the right columns), '
    '"select" (list of "alias.column", "*", "alias.*" or aggregates like "COUNT(*)", "AVG(alias.column)"), "distinct" (true/false), '
    '"where" (list of conditions, all must hold), "group_by" (list of "alias.column"), '
    '"having" (list of {"expr": aggregate, "op": ..., "value": ...}), "order_by" (list of {"expr": ..., "dir": "ASC"|"DESC"}), '
    '"limit" (number), "set_op" ({"op": "EXCEPT"|"INTERSECT"|"UNION", "query": STATE}).\n'
    'A condition is {"col": "alias.column", "op": one of = != > < >= <= LIKE "NOT LIKE" IN "NOT IN" BETWEEN "IS NULL" "IS NOT NULL", '
    '"value": a number, a string, a list, or {"query": STATE} for a subquery}, or {"or": [conditions]}. A subquery STATE has its own "from"/"joins".\n'
    'Rules: always write columns as alias.column; use the exact table and column names of the schema and values exactly as stored '
    '(see the database rows shown); "select" holds only what the question asks to see - a count or extreme value used only to '
    'choose or sort rows goes in "order_by"/"having", not in "select"; but for "for each X" / "per X" / "each X" questions '
    '"select" lists X (its name or id) together with the statistic; for a follow-up, start from the previous STATE, copy everything '
    'that still applies and change only what the question changes ("how about X" replaces the matching condition; "of these"/'
    '"among them" keeps the previous conditions and adds the new one; a new request for different columns changes only "select").\n'
    'Output exactly two lines:\nCHANGE: what this question keeps, replaces, adds or removes relative to the previous state '
    '(or "new" for the first question)\nSTATE: {...}\n\n'
    'Example (tables singer(singer_id, name, country, age), concert(concert_id, concert_name, year), '
    'singer_in_concert(concert_id, singer_id), employee(id, name, manager_id)):\n'
    'Q1: Which singers are older than 30?\nCHANGE: new\nSTATE: {"from": [{"table": "singer", "as": "s"}], "select": ["s.name"], '
    '"where": [{"col": "s.age", "op": ">", "value": 30}]}\n'
    'Q2: How many of them are from France?\nCHANGE: keep age > 30; add country = France; the answer becomes a count\n'
    'STATE: {"from": [{"table": "singer", "as": "s"}], "select": ["COUNT(*)"], "where": [{"col": "s.age", "op": ">", "value": 30}, '
    '{"col": "s.country", "op": "=", "value": "France"}]}\n'
    'Q3: Which concerts did they perform in?\nCHANGE: keep both conditions; select concert names instead of the count\n'
    'STATE: {"from": [{"table": "singer", "as": "s"}, {"table": "singer_in_concert", "as": "sc"}, {"table": "concert", "as": "c"}], '
    '"joins": [{"left": "sc.singer_id", "right": "s.singer_id"}, {"left": "sc.concert_id", "right": "c.concert_id"}], '
    '"select": ["c.concert_name"], "distinct": true, "where": [{"col": "s.age", "op": ">", "value": 30}, {"col": "s.country", "op": "=", "value": "France"}]}\n'
    'Q4: For each country, how many singers are there?\nCHANGE: new\n'
    'STATE: {"from": [{"table": "singer", "as": "s"}], "select": ["s.country", "COUNT(*)"], "group_by": ["s.country"]}\n'
    'Q5: Which employees manage at least two people? Give their names.\nCHANGE: new\n'
    'STATE: {"from": [{"table": "employee", "as": "e"}, {"table": "employee", "as": "m"}], "joins": [{"left": "e.manager_id", "right": "m.id"}], '
    '"select": ["m.name"], "group_by": ["m.id"], "having": [{"expr": "COUNT(*)", "op": ">=", "value": 2}]}\n'
    'Q6: Which singers never performed in a concert?\nCHANGE: new\n'
    'STATE: {"from": [{"table": "singer", "as": "s"}], "select": ["s.name"], "where": [{"col": "s.singer_id", "op": "NOT IN", "value": '
    '{"query": {"from": [{"table": "singer_in_concert", "as": "x"}], "select": ["x.singer_id"]}}}]}')


def _sc_json(txt):
    m = re.search(r'(?is)STATE\s*:\s*(\{.*\})', txt or '')
    raw = m.group(1) if m else ''
    for end in range(len(raw), 0, -1):
        if raw[end - 1] != '}': continue
        try: return json.loads(raw[:end]), raw[:end]
        except Exception: continue
    return None, raw


def stcomp(cfg, llm, prompter, state, db, q, sch):
    from mtsql.gen import state_compile as SC
    return _stcomp_impl(cfg, llm, prompter, state, db, q, _SC_SYS, SC)


def stcomp3(cfg, llm, prompter, state, db, q, sch):
    from mtsql.gen import state_compile3 as SC3
    return _stcomp_impl(cfg, llm, prompter, state, db, q, _SC3_SYS, SC3)


def _stcomp_impl(cfg, llm, prompter, state, db, q, _sys, SC):
    import json as _json
    from mtsql.gen.structured import _value_hint_line
    from mtsql.common import dataset_dir
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    allq = ' '.join([c.utterance for c in state.commits] + [q])
    body = f'Database schema (with sample rows):\n{ddl}\n\n' + _rf_rows(cfg.dataset, db, allq)
    _wh = bool(getattr(state, '_withhold', False)) and bool(state.commits)
    if state.commits:
        body += 'Previous questions:\n' + '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) + '\n'
        if not _wh:
            m = re.search(r'(?im)^\s*STATE\s*:\s*(.+)$', state.commits[-1].carried_text or '')
            body += f'Previous STATE: {m.group(1).strip() if m else "(unavailable)"}\n'
        body += '\n' + getattr(state, '_fb_note', '')
    else:
        body += 'This is the first question of the conversation.\n\n'
    body += f'Current question: {q}'
    msgs = [{'role': 'system', 'content': _sys}, {'role': 'user', 'content': body}]
    out = _chat(llm, msgs, cfg.max_tokens, getattr(cfg, 'think', False))
    txt = re.sub(r'(?s)<think>.*?</think>', '', out or '')
    schema = SC.load_schema(os.path.join(dataset_dir(cfg.dataset), 'tables.json'), db)
    st, raw = _sc_json(txt); sql = ''; err = ''
    try:
        if st is None: raise SC.CompileError('no valid JSON after STATE:')
        sql = SC.compile_state(st, schema)
    except Exception as e:
        err = str(e)[:200]
    if not sql:                                            # 编译失败:把错误回给模型,重试一次
        msgs += [{'role': 'assistant', 'content': txt.strip()},
                 {'role': 'user', 'content': f'The STATE could not be compiled: {err}. Output the corrected two lines.'}]
        out2 = _chat(llm, msgs, cfg.max_tokens, getattr(cfg, 'think', False))
        txt2 = re.sub(r'(?s)<think>.*?</think>', '', out2 or '')
        st2, raw2 = _sc_json(txt2)
        try:
            if st2 is not None: sql = SC.compile_state(st2, schema); txt, st, raw = txt2, st2, raw2; err = ''
        except Exception as e:
            err = str(e)[:200]
    ch = (re.search(r'(?im)^\s*CHANGE\s*:\s*(.+)$', txt) or [None, ''])[1].strip()
    stj = _json.dumps(st, ensure_ascii=False) if st is not None else raw.replace('\n', ' ')
    return f'CHANGE: {ch}\nSTATE: {stj}\n' + (f'COMPILE_ERROR: {err}\n' if err else '') + f'SQL: {sql or "SELECT_COMPILE_FAILED"}'   # 编译失败:执行必失败,不参与投票

# ------------------------------------------------------------------ altfirst(e234:推理方式多样性探针,首轮用)
_ALT_SYS = {
    'ra': ('You translate a question about a SQLite database into SQL. First write the query as a relational-algebra plan: '
           'numbered steps using selection (filter rows), projection (keep columns), join (with the join keys), grouping with aggregates, '
           'set operations, sorting and limit, each step naming the exact tables and columns. Then write the SQL that implements the plan.\n'
           'Output:\nPLAN:\n1. ...\nSQL: <one SQLite query on one line>'),
    'pandas': ('You translate a question about a SQLite database into SQL. First solve it in pandas, as if each table were a DataFrame '
               'with the same name and columns: write short pandas code that computes exactly the answer table. Then translate that code into one SQL query.\n'
               'Output:\nPANDAS:\n<code>\nSQL: <one SQLite query on one line>'),
    'manual': ('You translate a question about a SQLite database into SQL. First describe how a person holding printed copies of the tables '
               'would find the answer by hand: which table they look at first, which rows they mark, how they look up related rows in other tables, '
               'what they count, compare or sort, and exactly what they write down as the final answer (which columns, one line per what). '
               'Then write the SQL that does the same.\nOutput:\nBY HAND:\n1. ...\nSQL: <one SQLite query on one line>')}


def altfirst(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    body = f'Database schema (with sample rows):\n{ddl}\n\n' + _rf_rows(cfg.dataset, db, q) + f'Question: {q}'
    out = _chat(llm, [{'role': 'system', 'content': _ALT_SYS[cfg.alt_style]}, {'role': 'user', 'content': body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    return f'SQL: {_extract_sql(out)}'


# ------------------------------------------------------------------ qfirst(e327:当前问句优先、按需回看)
# 现役 8 链都按上一轮推进(history_mode=response,上一轮 SQL 为锚)。这里历史给出此前每一轮的问句与当时所用 SQL(编号),
# 先只读当前问句写出所求,再由模型自己判断承接哪一轮(可为更早轮或 none),最后写 SQL。不用任何表层锚点检测器。
# reldrv:同样的历史,程式换成"答案作为关系"重新推导(一行代表什么 / 输出列 / 成员规则)。plain:同样的历史与输出格式,去掉锚点两步(仅换模板的对照)。
_QF_HEAD = ('You write the SQLite query for the CURRENT question of a multi-turn conversation over a database. You see every '
            'earlier question, numbered, with the SQL that was used for it; those SQLs may contain mistakes.\n')
_QF_PROJ = ('Projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") selects *; a '
            'follow-up that only filters such a query keeps *; named attributes select only those columns; "how many" '
            'returns a single COUNT.\n')
_QF_PROG = {
    'anchor': ('Work in this order and output exactly these labelled lines:\n'
               'NEED: read the current question on its own first and state what it asks for - the kind of thing returned, '
               'the attributes or count wanted, and the conditions the question itself states.\n'
               'ANCHOR: the number of the earlier turn that the current question builds on, or "none" if it can be answered '
               'without any earlier turn. A follow-up often continues the turn just before it, but it can also go back to an '
               'earlier turn, or ask something new about the same database; decide from what the current question refers to, '
               'not from position.\n'
               'CARRY: the conditions, joins or grouping of the ANCHOR turn that still apply to the current question, or "none".\n'
               'SQL: one SQLite query on one line that answers NEED with CARRY.\n'),
    'reldrv': ('Before writing SQL, derive the answer as a relation and output exactly these labelled lines:\n'
               'ROW: what one row of the answer stands for (one per which entity or group, or a single row holding a value), '
               'and whether the same entity may appear more than once.\n'
               'COLUMNS: the exact output columns, in order.\n'
               'MEMBERSHIP: the rule that decides which rows belong to the answer, written as conditions joined by AND, OR '
               'or AND NOT. When the answer combines two separately described groups, state each group and how they are combined. '
               'Take from the earlier turns only what the current question still refers to.\n'
               'SQL: one SQLite query on one line that implements ROW, COLUMNS and MEMBERSHIP exactly.\n'),
    'plain': ('Output exactly these labelled lines:\n'
              'NEED: what the current question asks for.\n'
              'SQL: one SQLite query on one line that answers it.\n')}


def qfirst(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    v = getattr(cfg, 'qfirst_variant', 'anchor')
    hist = '\n'.join(f'Turn {k + 1}: {c.utterance}\n  SQL: {c.pred_sql or "(none)"}' for k, c in enumerate(state.commits))
    body = (f'Database schema:\n{ddl}\n\nEarlier turns:\n{hist or "(none - this is the first question)"}\n\n'
            f'Current question (turn {len(state.commits) + 1}): {q}')
    out = _chat(llm, [{'role': 'system', 'content': _QF_HEAD + _QF_PROG[v] + _QF_PROJ}, {'role': 'user', 'content': body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    keep = [m.group(0).strip() for m in re.finditer(r'(?im)^\s*(NEED|ANCHOR|CARRY|ROW|COLUMNS|MEMBERSHIP)\s*:.*$', out or '')]
    return '\n'.join(keep + [f'SQL: {_extract_sql(out)}'])


# ------------------------------------------------------------------ witness(e334:证据先于候选,用户 10-31 第 3 点)
# 推理对象从"六行程式 / 计划"换成数据库记录上的可核验证据:第 1 次调用只定 一行代表什么 / 连接路径 / 条件,并写两条行级探查
# (正见证 = 应计入答案的具体记录;反见证 = 同一路径上恰好不满足某一条件的相似记录),不写最终 SQL;执行探查(前 8 行 + 总数);
# 第 2 次调用先核对证据(记录是否真符合问句、粒度是否对、反见证是否只差该条件),再定答案形式(取哪些列 / 数什么 / 按什么分组),
# 最后由此编译 SQL。历史格式同 qfirst(此前每轮问句 + 当时 SQL),便于与 plain 对照。
_WT_PLAN = ('You answer questions over a SQLite database by first finding the concrete records that justify the answer. You see '
            'every earlier question of the conversation, numbered, with the SQL that was used for it; those SQLs may contain mistakes.\n'
            'For the CURRENT question do NOT write the final query yet. Output exactly these labelled lines:\n'
            'ROW: what one underlying record stands for (which entity or which pairing of entities), before any counting or grouping.\n'
            'PATH: the tables to go through and the join keys (table.column = table.column), or "single table".\n'
            'CONDITIONS: the conditions a record must satisfy, numbered 1, 2, ... - those stated by the current question plus '
            'those of earlier turns that the current question still refers to; "none" if every record counts.\n'
            'POSITIVE: one SQLite query on one line that lists the records that should count toward the answer, at ROW level '
            '(no COUNT/SUM/AVG/GROUP BY), showing an identifying column (id or name) and every column used in CONDITIONS. '
            'Do not add LIMIT; the system shows the first rows and the total count.\n'
            'NEGATIVE: one SQLite query on one line that lists similar records along the same PATH that should NOT count - '
            'records that fail exactly one of the CONDITIONS (same columns as POSITIVE, no LIMIT); or "none" if there are no conditions.\n'
            'NEGATIVE FAILS: the number of the condition the NEGATIVE records fail, or "none".\n'
            'For "most / least / highest / lowest" or count questions, POSITIVE still lists the individual underlying records (the ones '
            'that would be counted, summed or compared), not the aggregated result. Do all deliberation before answering; each labelled '
            'line is written once, on one line, with no second thoughts in it.\n')
_WT_FINAL = ('You write the final SQLite query for the CURRENT question of a multi-turn conversation from evidence you gathered. '
             'You are given the conversation, your plan, and the records your two probe queries returned from the database '
             '(first rows and total count).\n'
             'Output exactly these labelled lines:\n'
             'CHECK: do the POSITIVE records really fit the current question (right entity, right level, every condition, nothing '
             'extra)? Do the NEGATIVE records differ from them only by the intended condition? If the evidence shows a mistake '
             '(no rows, wrong records, the same entity repeated by the join, a wrong join key, a condition the question did not '
             'ask for or one it did ask for missing), say how ROW, PATH or CONDITIONS must change.\n'
             'ANSWER: the answer derived from the (corrected) records - which columns are returned, whether the records are '
             'counted / summed / averaged and over what (distinct entities or rows), grouping, ordering and limit, set operations.\n'
             'SQL: one SQLite query on one line that implements the corrected records and ANSWER.\n'
             'The identifying and condition columns shown in the probes were only for checking: return only what the question asks for. '
             'Do all deliberation before answering; CHECK and ANSWER take at most three sentences each, and the SQL line contains only the query.\n')


def _wt_probe(dataset, db, sql, n=8, budget=2_000_000):
    """只读执行探查:前 n 行 + 总数(另一条 COUNT 查询);进度回调限步，超限按超时。"""
    import sqlite3
    from mtsql.common import db_path
    sql = (sql or '').strip().rstrip(';')
    if not sql or sql.lower() == 'none' or not re.match(r'(?is)^\s*(select|with)\b', sql): return '(no query)'
    try:
        con = sqlite3.connect(f'file:{db_path(dataset, db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        k = [0]
        def _ph():
            k[0] += 1
            return 1 if k[0] > budget // 1000 else 0
        con.set_progress_handler(_ph, 1000)
        cur = con.execute(f'SELECT * FROM ({sql}) LIMIT {n}'); cols = [d[0] for d in cur.description]; rows = cur.fetchall()
        k[0] = 0
        try: tot = con.execute(f'SELECT COUNT(*) FROM ({sql})').fetchone()[0]
        except Exception: tot = '?'
        con.close()
    except Exception as e:
        return f'(error: {str(e)[:160]})'
    if not rows: return f'columns ({", ".join(cols)}); 0 rows'
    cell = lambda v: (str(v)[:40] + '...') if len(str(v)) > 40 else str(v)
    return (f'columns ({", ".join(cols)}); {tot} rows in total; first {len(rows)}:\n' +
            '\n'.join('  (' + ', '.join(cell(v) for v in r) + ')' for r in rows))


def witness(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    hist = '\n'.join(f'Turn {k + 1}: {c.utterance}\n  SQL: {c.pred_sql or "(none)"}' for k, c in enumerate(state.commits))
    body = (f'Database schema:\n{ddl}\n\nEarlier turns:\n{hist or "(none - this is the first question)"}\n\n'
            f'Current question (turn {len(state.commits) + 1}): {q}')
    think = getattr(cfg, 'think', False)
    p1 = _chat(llm, [{'role': 'system', 'content': _WT_PLAN}, {'role': 'user', 'content': body}], cfg.max_tokens, think)
    g = lambda lab, t: (re.search(rf'(?im)^\s*{lab}\s*:\s*(.+)$', t or '') or [None, ''])[1].strip()
    plan = '\n'.join(f'{lab}: {g(lab, p1)}' for lab in ('ROW', 'PATH', 'CONDITIONS', 'POSITIVE', 'NEGATIVE', 'NEGATIVE FAILS'))
    ev = (f'POSITIVE records: {_wt_probe(cfg.dataset, db, g("POSITIVE", p1))}\n'
          f'NEGATIVE records: {_wt_probe(cfg.dataset, db, g("NEGATIVE", p1))}')
    p2 = _chat(llm, [{'role': 'system', 'content': _WT_FINAL + _QF_PROJ},
                     {'role': 'user', 'content': f'{body}\n\nYour plan:\n{plan}\n\nEvidence from the database:\n{ev}'}],
               cfg.max_tokens, think)
    m = list(re.finditer(r'(?im)^\s*SQL\s*:', p2 or ''))
    sql = _extract_sql(p2[m[-1].start():].split('\n')[0][4:] if m else p2)
    if sql and not re.search(r'(?i)\border\s+by\b', sql):          # e334:探查只见一行 ⇒ 模型补 LIMIT 1(看数据的副作用),无 ORDER BY 的结尾 LIMIT 去掉
        sql = re.sub(r'(?i)\s*\blimit\s+\d+\s*;?\s*$', '', sql)
    return '\n'.join([plan, ev.replace('\n', ' / '), f'CHECK: {g("CHECK", p2)}', f'ANSWER: {g("ANSWER", p2)}', f'SQL: {sql}'])


# e334 v2(train 诊断):看数据的三个副作用 —— 把探查里见到的 id / 数值抄进 SQL(无依据字面值 183 vs plain 108,对率 29%)、
# 带出探查用的标识列、只见一行补 LIMIT;另:正见证空 / 报错时模型多数不改解释 ⇒ 由执行结果确定性触发一次重新规划。
_WT2_VAL = ('Write every condition with the values stated in the current or earlier questions (names, titles, words), or with a '
            'subquery that finds them; never copy an id, code, number or date that you only saw in the probe records - the query '
            'must stay correct if the data changes.\n')
_WT2_FINAL = _WT_FINAL.replace('SQL: one SQLite query',
                               'RETURN: the columns the question asks for, and nothing else (no identifying or condition columns '
                               'unless the question asks for them).\nSQL: one SQLite query') + _WT2_VAL + \
             'The number of probe rows says nothing about how many rows the answer has; add LIMIT only when the question asks for the top / first few.\n'


def witness2(cfg, llm, prompter, state, db, q, sch):
    ddl = prompter._pm.get_db_prompt(prompter._args, db)
    hist = '\n'.join(f'Turn {k + 1}: {c.utterance}\n  SQL: {c.pred_sql or "(none)"}' for k, c in enumerate(state.commits))
    body = (f'Database schema:\n{ddl}\n\nEarlier turns:\n{hist or "(none - this is the first question)"}\n\n'
            f'Current question (turn {len(state.commits) + 1}): {q}')
    think = getattr(cfg, 'think', False)
    g = lambda lab, t: (re.search(rf'(?im)^\s*{lab}\s*:\s*(.+)$', t or '') or [None, ''])[1].strip()
    labs = ('ROW', 'PATH', 'CONDITIONS', 'POSITIVE', 'NEGATIVE', 'NEGATIVE FAILS')
    msgs = [{'role': 'system', 'content': _WT_PLAN + _WT2_VAL}, {'role': 'user', 'content': body}]
    p1 = _chat(llm, msgs, cfg.max_tokens, think)
    pos = _wt_probe(cfg.dataset, db, g('POSITIVE', p1)); redo = ''
    if pos == '(no query)' or pos.startswith('(error') or pos.endswith('; 0 rows'):
        plan0 = '\n'.join(f'{lab}: {g(lab, p1)}' for lab in labs)
        p1b = _chat(llm, msgs + [{'role': 'assistant', 'content': plan0},
                                 {'role': 'user', 'content': f'Your POSITIVE query returned: {pos}\nSo the plan is wrong somewhere - a value '
                                  'written differently in the data, a wrong column, table or join key, or a condition the question did not '
                                  'ask for. Write the revised plan with the same labelled lines.'}], cfg.max_tokens, think)
        if g('POSITIVE', p1b):
            pos1 = _wt_probe(cfg.dataset, db, g('POSITIVE', p1b)); redo = f'REPLAN: first POSITIVE gave {pos[:80]}'
            p1, pos = p1b, pos1
    plan = '\n'.join(f'{lab}: {g(lab, p1)}' for lab in labs)
    ev = f'POSITIVE records: {pos}\nNEGATIVE records: {_wt_probe(cfg.dataset, db, g("NEGATIVE", p1))}'
    p2 = _chat(llm, [{'role': 'system', 'content': _WT2_FINAL + _QF_PROJ},
                     {'role': 'user', 'content': f'{body}\n\nYour plan:\n{plan}\n\nEvidence from the database:\n{ev}'}],
               cfg.max_tokens, think)
    m = list(re.finditer(r'(?im)^\s*SQL\s*:', p2 or ''))
    sql = _extract_sql(p2[m[-1].start():].split('\n')[0][4:] if m else p2)
    if sql and not re.search(r'(?i)\border\s+by\b', sql):
        sql = re.sub(r'(?i)\s*\blimit\s+\d+\s*;?\s*$', '', sql)
    return '\n'.join([plan] + ([redo] if redo else []) + [ev.replace('\n', ' / '), f'CHECK: {g("CHECK", p2)}', f'ANSWER: {g("ANSWER", p2)}',
                      f'RETURN: {g("RETURN", p2)}', f'SQL: {sql}'])


# ------------------------------------------------------------------ e335:一次调用、只换解题流程的三种新范式(用户 11-03)
# linkfirst:先模式落地(表 / 连接路径 / 每列角色 / 取值落列)再写 SQL —— 决策对象是模式元素,不同于 A7(先定操作)。
# subgoal  :把多轮问题拆成原子子目标(含仍然有效的早先要求),逐个对应到 SQL 子句,再组装。
# delta    :从上一轮 SQL 读出上一状态 → 逐成分标注 保留/新增/替换/删除 → 更新后状态 → SQL;显式区分继承与本轮变化。
#            与 compedit 不同:模型自己写完整状态与 SQL(无编辑执行器),且每个成分都必须给出处置;与 stcomp 不同:无编译器。
# 历史统一为"此前各问 + 上一轮 SQL"(pred_sql,同步时即共识 SQL);独立模式(_withhold)不给上一轮 SQL。
_FL_PROJ = ('Projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") selects *; a '
            'follow-up that only filters such a query keeps *; named attributes select only those columns; "how many" '
            'returns a single COUNT.\n')
_FL_SYS = {
    'linkfirst': (
        'You write ONE SQLite query for the CURRENT question of a multi-turn conversation over a database. Work schema-first: '
        'ground the question in the schema before writing any SQL.\n'
        'Output exactly these labelled lines and nothing else:\n'
        'TABLES: every table the query needs, each followed by the words of the conversation that require it, e.g. singer <- "singers"\n'
        'JOINS: the join path connecting those tables, as t1.col = t2.col along the foreign keys of the schema, or "none"\n'
        'COLUMNS: every column the query uses, each with its role in brackets: output, filter, group or order, e.g. singer.Name(output), singer.Age(filter)\n'
        'VALUES: each literal value -> table.column, written exactly as stored in the data, or "none"\n'
        'SQL: one SQLite query on one line that uses exactly these tables, joins, columns and values\n'
        'For a follow-up, the previous SQL shows what has been grounded so far: keep the tables, columns and values that still apply.\n'),
    'subgoal': (
        'You write ONE SQLite query for the CURRENT question of a multi-turn conversation over a database. First break what the '
        'current question asks, read in the context of the conversation, into independent subgoals, then assemble the query.\n'
        'Output exactly these labelled lines and nothing else:\n'
        'SUBGOALS:\n'
        'G1: <one atomic requirement of the answer, in plain words> => <the SQL clause that realizes it>\n'
        'G2: ...\n'
        '(one requirement per line: what is returned, each condition on the rows, grouping, ordering and how many rows, set operations or '
        'nested lookups; include every requirement from earlier questions that still applies, and leave out the ones the current question drops)\n'
        'SQL: one SQLite query on one line that realizes all subgoals and nothing else\n'),
    'delta': (
        'You write ONE SQLite query for the CURRENT question of a multi-turn conversation over a database. Keep what the conversation '
        'has established apart from what the current question changes.\n'
        'A query state has five parts: FROM (tables and join keys), OUTPUT (returned columns or aggregates), WHERE (row conditions), '
        'GROUP (grouping and group conditions), ORDER (ordering and limit).\n'
        'Output exactly these labelled lines and nothing else:\n'
        'PREVIOUS: the state read off the Previous SQL given below, part by part (FROM ...; OUTPUT ...; WHERE ...; GROUP ...; ORDER ...; "none" for an empty part), or "none" for the first question\n'
        'CHANGES: one decision for EVERY part, each one of keep / add <x> / replace <x> -> <y> / drop <x>, followed by the words of the '
        'current question that cause it (quote those words), in the form FROM <decision>; OUTPUT <decision>; WHERE <decision>; GROUP <decision>; ORDER <decision>\n'
        'STATE: the updated state, part by part\n'
        'SQL: one SQLite query on one line that implements STATE exactly\n'
        'For the first question every part is "add" (or "keep" for an empty part).\n')}


# ------------------------------------------------------------------ e339:用户 11-05 多样性候选(均一次调用)
# decomp   :理解 + 表列 → 约束 → 按执行顺序的伪 SQL → SQL(相对 plan1 新增的是伪 SQL 这一步,且不写 INTENT 改写)
# schemag  :先写本题相关的 schema 摘要(主键 / 外键 / 列含义 / 枚举值)再写 SQL;输入带列画像,枚举值有真实依据
# ctefirst :输出语言换成命名步骤链(WITH step1 ... ),逐步构造中间结果
# zh       :提示与推理全程中文(表列取值保持原文),换推理语言
_FL_SYS.update({
    'decomp': (
        'You write ONE SQLite query for the CURRENT question of a multi-turn conversation over a database, in four steps.\n'
        'Output exactly these labelled lines and nothing else:\n'
        'UNDERSTAND: what the current question asks for, read in the context of the conversation, in one sentence; then the tables and columns the answer needs.\n'
        'CONSTRAINTS: one item each for filter, aggregate, group, join and order, stating what the question requires or "none", in the form filter: ...; aggregate: ...; group: ...; join: ...; order: ...\n'
        'PSEUDO: the logic as pseudo-SQL in execution order, steps separated by " -> ": FROM ... -> JOIN ... -> WHERE ... -> GROUP ... -> HAVING ... -> SELECT ... -> ORDER / LIMIT ... (skip steps that do not apply)\n'
        'SQL: one SQLite query on one line that implements PSEUDO exactly\n'),
    'schemag': (
        'You write ONE SQLite query for the CURRENT question of a multi-turn conversation over a database. Do not start from the raw schema: first '
        'write a compact digest of the part of the schema this question may need, then write the query from that digest.\n'
        'Output exactly these labelled lines and nothing else:\n'
        'DIGEST:\n'
        'one line per table that may be needed, giving the table name, its primary key (PK), its foreign keys (FK column -> other_table.column, or no FK), and for each column that may matter what it '
        'means in plain words, with its categorical values in square brackets exactly as stored when the column has few values (take them from the column profile, do not invent them)\n'
        'SQL: one SQLite query on one line, using only tables, join keys, columns and stored values from DIGEST\n'),
    'ctefirst': (
        'You write ONE SQLite query for the CURRENT question of a multi-turn conversation over a database, as a chain of named steps.\n'
        'Output exactly these labelled lines and nothing else:\n'
        'STEPS: one short phrase for each intermediate result the answer is built from, in order, as step1: ...; step2: ...\n'
        'SQL: one SQLite query on one line of the form WITH step1 AS (SELECT ...), step2 AS (SELECT ... FROM step1 ...) SELECT ... FROM stepN; each step computes one '
        'intermediate result; if one step is enough, write a plain SELECT\n'),
    'zh': (
        '你要为一段多轮对话中的"当前问题"写一条 SQLite 查询。问题和数据库都是英文的,请全程用中文思考和分析;表名、列名和数据取值保持原文,不要翻译。\n'
        '严格输出以下带标签的行,不要输出其他内容:\n'
        '问题: 结合此前的对话,把当前问题改写成一句完整、不依赖上文的中文\n'
        '分析: 用中文逐条说明答案要用哪些表和列、哪些行符合条件、是否需要分组、排序或集合运算、最终返回什么\n'
        'SQL: 一行 SQLite 查询\n')})
_FL_PROJ_ZH = '返回列约定:问"有哪些 X / 列出 X"这类整体实体时用 SELECT *;只是在此基础上加过滤的追问保持 *;问到具体属性就只选这些列;"多少"返回单个 COUNT。\n'


def _shuffle_schema(text, db, mode):
    """e339:按库固定种子打乱 schema 表序;M-Schema 时各表内列序也打乱(外键块留在末尾)。内容不变。"""
    import random, hashlib
    rng = random.Random(int(hashlib.md5(('shuffle|' + db).encode()).hexdigest()[:8], 16))
    if mode == 'mschema':
        head, _, rest = text.partition('# Table:')
        body, sep, fk = rest.partition('【Foreign keys】')
        blocks = [b for b in re.split(r'(?m)^# Table:', '# Table:' + body) if b.strip()]
        out = []
        for b in blocks:
            ls = b.rstrip().split('\n')
            cols = [l for l in ls if l.startswith('(')]; rng.shuffle(cols); k = 0
            for i, l in enumerate(ls):
                if l.startswith('('): ls[i] = cols[k]; k += 1
            out.append('# Table:' + '\n'.join(ls))
        rng.shuffle(out)
        return head + '\n'.join(out) + ('\n' + sep + fk if sep else '')
    blocks = re.split(r'(?mi)(?=^create table )', text)
    head, blocks = (blocks[0], blocks[1:]) if blocks and not blocks[0].lower().startswith('create table') else ('', blocks)
    rng.shuffle(blocks)
    return head + ''.join(b if b.endswith('\n') else b + '\n' for b in blocks).rstrip('\n')


def _fl_db_view(cfg, prompter, db):
    """e339:_flow / plan2 的 schema 视图。默认(ddl、不乱序、无画像)= 原 get_db_prompt,逐字不变。"""
    mode = getattr(cfg, 'schema_mode', 'ddl')
    if mode == 'mschema':
        from mtsql.schema.mschema import build_mschema
        s = build_mschema(prompter._args.dataset, db)
    else:
        s = prompter._pm.get_db_prompt(prompter._args, db)
    if getattr(cfg, 'schema_shuffle', False): s = _shuffle_schema(s, db, mode)
    if getattr(cfg, 'schema_profile', False):
        from mtsql.schema.profile import column_profile
        s = s + '\n' + column_profile(prompter._args.dataset, db)
    return s


def _fl_fields(sql, mode):
    """e335:由 gold SQL 确定性反推本范式的字段行(linkfirst:TABLES/JOINS/COLUMNS/VALUES;subgoal:SUBGOALS),供示例使用。"""
    import sqlglot
    from sqlglot import exp
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if a is None: return None
    al = {}
    for t in a.find_all(exp.Table): al[(t.alias_or_name or t.name).lower()] = t.name
    tabs = list(dict.fromkeys(t.name for t in a.find_all(exp.Table)))
    def col(c):
        tb = al.get((c.table or '').lower()) or (tabs[0] if len(tabs) == 1 else '')
        return f'{tb}.{c.name}' if tb else c.name
    def txt(e): return e.sql(dialect='sqlite')
    if mode == 'linkfirst':
        joins = [f'{col(e.this)} = {col(e.expression)}' for j in a.find_all(exp.Join) if j.args.get('on')
                 for e in j.args['on'].find_all(exp.EQ) if isinstance(e.this, exp.Column) and isinstance(e.expression, exp.Column)]
        cols = []
        for s in a.find_all(exp.Select):
            for e in s.expressions:
                cs = list(e.find_all(exp.Column))
                cols += [f'{col(c)}(output)' for c in cs] or [f'{txt(e)}(output)']
            for key, role in (('where', 'filter'), ('group', 'group'), ('having', 'group'), ('order', 'order')):
                if s.args.get(key): cols += [f'{col(c)}({role})' for c in s.args[key].find_all(exp.Column)]
        vals = []
        for cmp in a.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like):
            c, v = cmp.this, cmp.expression
            if isinstance(v, exp.Column) and isinstance(c, exp.Literal): c, v = v, c
            if isinstance(c, exp.Column) and isinstance(v, exp.Literal): vals.append(f'{txt(v)} -> {col(c)}')
        return (f'TABLES: {", ".join(tabs)}\nJOINS: {"; ".join(dict.fromkeys(joins)) or "none"}\n'
                f'COLUMNS: {", ".join(dict.fromkeys(cols))}\nVALUES: {"; ".join(dict.fromkeys(vals)) or "none"}\n')
    if isinstance(a, (exp.Union, exp.Intersect, exp.Except)):
        op = {exp.Union: 'UNION', exp.Intersect: 'INTERSECT', exp.Except: 'EXCEPT'}[type(a)]
        return (f'SUBGOALS:\nG1: the rows of the first part => {txt(a.this)}\n'
                f'G2: combined with the second part by {op} => {op} {txt(a.expression)}\n')
    if not isinstance(a, exp.Select): return None
    dis = 'DISTINCT ' if a.args.get('distinct') else ''
    g = [(f'return {dis.lower()}' + ', '.join(txt(e) for e in a.expressions), f'SELECT {dis}' + ', '.join(txt(e) for e in a.expressions))]
    w = a.args.get('where')
    if w:
        conj = list(w.this.flatten()) if isinstance(w.this, exp.And) else [w.this]
        g += [(f'only rows with {txt(c)}', f'WHERE {txt(c)}') for c in conj]
    if a.args.get('group'): g.append((f'one result per {", ".join(txt(e) for e in a.args["group"].expressions)}', txt(a.args['group'])))
    if a.args.get('having'): g.append((f'only groups with {txt(a.args["having"].this)}', txt(a.args['having'])))
    if a.args.get('order'):
        lim = a.args.get('limit')
        g.append((f'sorted by {", ".join(txt(e) for e in a.args["order"].expressions)}' + (f', keep the first {txt(lim.expression)}' if lim else ''),
                  txt(a.args['order']) + (f' {txt(lim)}' if lim else '')))
    return 'SUBGOALS:\n' + ''.join(f'G{i}: {x} => {y}\n' for i, (x, y) in enumerate(g, 1))


def _fl_demos(cfg, prompter, state, q, mode):
    k = int(getattr(cfg, 'flow_demos', 0) or 0)
    if k <= 0 or mode not in ('linkfirst', 'subgoal') or getattr(prompter, '_tindex', None) is None: return ''
    if not state.commits and not getattr(cfg, 'flow_demos_first', True): return ''     # e335 11-04 条件化：首轮关示例
    mt = int(getattr(cfg, 'flow_demos_maxtab', 0) or 0)
    if mt and state.commits and len(set(re.findall(r'\b(?:from|join)\s+([a-z_0-9]+)', (state.commits[-1].pred_sql or '').lower()))) >= mt:
        return ''                                                                      # e335 11-04 晚：复杂 schema 门控(上一轮 SQL 用表 ≥ mt)
    if state.commits and getattr(cfg, 'flow_demos_retr', 'lex') in ('ls', 'es'):
        # e335 11-04:词面(ls,train 两数据集离线命中率最高)或语义 bge(es)前 30 → 按"示例上一轮 SQL 骨架 vs 本链上一轮 SQL 骨架"词元 Jaccard 重排(同分保持原名次)
        from mtsql.planning.transition import skeletonize
        pv = state.commits[-1].pred_sql or ''
        ex = ((cfg.flow_demos_retr == 'es' and prompter._tindex.retrieve(q, 30, prev_q=state.commits[-1].utterance, embed=True))
              or prompter._tindex.retrieve(q, 30, prev_q=state.commits[-1].utterance))
        tk = lambda s: set(re.findall(r'[a-z_]+|[<>=!]+|\(|\)|\*', (s or '').lower()))
        r = tk(skeletonize(pv)) if pv else set()
        sim = lambda e: len(r & tk(skeletonize(e.get('prev_sql') or ''))) / max(1, len(r | tk(skeletonize(e.get('prev_sql') or ''))))
        ex = [ex[i] for i in sorted(range(len(ex)), key=lambda i: (-sim(ex[i]), i))][:k] if r else ex[:k]
    elif state.commits and getattr(cfg, 'flow_demos_retr', 'lex') == 'cov':
        # e335 11-04 晚：覆盖式 —— 词面前 30 中最常见的 k 种修改动作各取名次最高的一例(不足 k 种按名次补齐),按原名次排列
        l30 = prompter._tindex.retrieve(q, 30, prev_q=state.commits[-1].utterance)
        acts = [_demo_action(e.get('prev_sql') or '', e['cur_sql']) for e in l30]
        from collections import Counter as _C
        pick = [next(i for i in range(len(l30)) if acts[i] == a) for a, _ in _C(acts).most_common(k)]
        pick += [i for i in range(len(l30)) if i not in pick][:k - len(pick)]
        ex = [l30[i] for i in sorted(pick)]
    else:
        ex = (prompter._tindex.retrieve(q, k, prev_q=state.commits[-1].utterance) if state.commits
              else prompter._tindex.retrieve_first(q, k))
    lab = bool(state.commits) and getattr(cfg, 'flow_demos_act', False)
    blk = []
    for e in ex:
        f = _fl_fields(e['cur_sql'], mode)
        if not f: continue
        pre = f'Previous question: {e["prev_q"]}\nPrevious SQL: {e["prev_sql"]}\n' if state.commits and e.get('prev_sql') else ''
        ch = f'Change from the previous SQL: {_ACT_TXT.get(_demo_action(e.get("prev_sql") or "", e["cur_sql"]), "other")}\n' if lab else ''
        blk.append(f'{pre}Current question: {e["cur_q"]}\n{ch}{f}SQL: {e["cur_sql"]}')
    if not blk: return ''
    head = ('Worked examples from other databases (correct queries; the labelled lines are read off the correct SQL, '
            'without the quoted words):\n\n')
    if lab:
        head = ('Worked examples from other databases (correct queries; each is labelled with the kind of change it makes to its previous SQL). '
                'First decide which kind of change the current question makes to the Previous SQL; follow only the examples whose change is of '
                'the same kind, and ignore the others (if none matches, ignore all of them):\n\n')
    return head + '\n\n'.join(blk) + '\n\n---\n\n'


# e335 11-04 晚：示例修改动作(与 e335 diag_retr.py 的 action() 同口径;主标签按优先级)
_ACT_TXT = {'INDEP': 'a new query on different tables', 'SETNEST': 'add a set operation or a nested subquery', 'JOIN': 'change the tables (add or remove a join)',
            'GROUP': 'change the grouping', 'AGG': 'change the aggregate in the output', 'ORDER': 'change the ordering or the limit',
            'ADDF': 'add a filter condition', 'DELF': 'remove a filter condition', 'CHGF': 'change a filter condition',
            'PROJ': 'change the output columns', 'SAME': 'keep the same query'}
_DA = {}


def _demo_feats(sql):
    if sql in _DA: return _DA[sql]
    import sqlglot
    from sqlglot import exp
    def nrm(e):
        e = e.copy()
        for c in e.find_all(exp.Column): c.set('table', None)
        return e.sql(dialect='sqlite').lower()
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
        sel = a if isinstance(a, exp.Select) else (a.find(exp.Select) or a)
        w = sel.args.get('where')
        conj = {nrm(c) for c in (w.this.flatten() if isinstance(w.this, exp.And) else [w.this])} if w else set()
        f = dict(tabs=frozenset(t.name.lower() for t in a.find_all(exp.Table)), where=conj,
                 proj=frozenset(nrm(e) for e in sel.expressions), agg=frozenset(type(x).__name__ for e in sel.expressions for x in e.find_all(exp.AggFunc)),
                 group=bool(sel.args.get('group')) and nrm(sel.args['group']), order=(bool(sel.args.get('order')) and nrm(sel.args['order'])) or None,
                 limit=bool(sel.args.get('limit')), setop=isinstance(a, (exp.Union, exp.Intersect, exp.Except)), nest=len(list(a.find_all(exp.Select))) > 1)
    except Exception: f = None
    _DA[sql] = f; return f


def _demo_action(prev, cur):
    p, c = _demo_feats(prev), _demo_feats(cur)
    if p is None or c is None: return 'NA'
    if not (p['tabs'] & c['tabs']): return 'INDEP'
    if (c['setop'] and not p['setop']) or (c['nest'] and not p['nest']): return 'SETNEST'
    if p['tabs'] != c['tabs']: return 'JOIN'
    if p['group'] != c['group']: return 'GROUP'
    if p['agg'] != c['agg']: return 'AGG'
    if p['order'] != c['order'] or p['limit'] != c['limit']: return 'ORDER'
    if p['where'] != c['where']:
        if c['where'] > p['where']: return 'ADDF'
        if c['where'] < p['where']: return 'DELF'
        return 'CHGF'
    if p['proj'] != c['proj']: return 'PROJ'
    return 'SAME'


def _flow(cfg, llm, prompter, state, db, q, mode):
    ddl = _fl_db_view(cfg, prompter, db)
    zh = mode == 'zh'
    L = (dict(sch='数据库模式', pq='此前的问题', ps='上一轮 SQL', none='(无)', first='这是对话的第一个问题。', cur='当前问题') if zh else
         dict(sch='Database schema', pq='Previous questions', ps='Previous SQL', none='(none)', first='This is the first question of the conversation.', cur='Current question'))
    body = _fl_demos(cfg, prompter, state, q, mode) + f'{L["sch"]}:\n{ddl}\n\n'
    if state.commits:
        body += f'{L["pq"]}:\n' + '\n'.join(f'{k + 1}. {c.utterance}' for k, c in enumerate(state.commits)) + '\n'
        if getattr(state, '_withhold', False):                     # e184:独立模式
            body += _WH_NOTE
        else:
            body += f'{L["ps"]}: {state.commits[-1].pred_sql or L["none"]}\n'
        body += '\n' + getattr(state, '_fb_note', '')
    else:
        body += L['first'] + '\n\n'
    body += f'{L["cur"]}: {q}'
    out = _chat(llm, [{'role': 'system', 'content': _FL_SYS[mode] + (_FL_PROJ_ZH if zh else _FL_PROJ)}, {'role': 'user', 'content': body}],
                cfg.max_tokens, getattr(cfg, 'think', False))
    txt = re.sub(r'(?s)<think>.*?</think>', '', out or '')
    if zh: txt = txt.replace('SQL：', 'SQL:')
    m = list(re.finditer(r'(?im)^\s*SQL\s*:', txt))
    head = txt[:m[-1].start()].strip() if m else ''
    return f'{head}\nSQL: {_extract_sql(txt[m[-1].start():] if m else txt)}'.strip()


def linkfirst(cfg, llm, prompter, state, db, q, sch): return _flow(cfg, llm, prompter, state, db, q, 'linkfirst')
def subgoal(cfg, llm, prompter, state, db, q, sch): return _flow(cfg, llm, prompter, state, db, q, 'subgoal')
def delta(cfg, llm, prompter, state, db, q, sch): return _flow(cfg, llm, prompter, state, db, q, 'delta')
def decomp(cfg, llm, prompter, state, db, q, sch): return _flow(cfg, llm, prompter, state, db, q, 'decomp')
def schemag(cfg, llm, prompter, state, db, q, sch): return _flow(cfg, llm, prompter, state, db, q, 'schemag')
def ctefirst(cfg, llm, prompter, state, db, q, sch): return _flow(cfg, llm, prompter, state, db, q, 'ctefirst')
def zh(cfg, llm, prompter, state, db, q, sch): return _flow(cfg, llm, prompter, state, db, q, 'zh')


MODES = {'altfirst': altfirst, 'evid': evid, 'link2': link2, 'plan2': plan2, 'rewrite': rewrite, 'edit': edit, 'chainrw': chainrw, 'opsfirst': opsfirst, 'opfirst': opfirst, 'resfirst': resfirst, 'stcomp': stcomp, 'stcomp3': stcomp3, 'qfirst': qfirst, 'witness': witness, 'witness2': witness2, 'linkfirst': linkfirst, 'subgoal': subgoal, 'delta': delta, 'decomp': decomp, 'schemag': schemag, 'ctefirst': ctefirst, 'zh': zh}


def generate(cfg, llm, prompter, state, db, q, sch):
    return MODES[cfg.gen_mode](cfg, llm, prompter, state, db, q, sch)
