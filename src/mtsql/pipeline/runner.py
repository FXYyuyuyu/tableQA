"""The per-dialogue loop: predicted history, single primary generation (M0/M1), traces, resume.

Cost profile: 1 LLM call per turn (+ rare empty-response retries) — deliberately in the same
cost class as single-pass SOTA systems; the brute-force candidate paradigm netted ~0 here
(docs/RESEARCH_LEDGER.md).

Dialogs run concurrently (cfg.n_workers): each owns its DialogueState and only its turns are
ordered, so nothing is shared but the (locked) TraceWriter."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

from mtsql.common import db_path, write_json
from mtsql.data.loader import load_dialogues
from mtsql.execution import executor
from mtsql.gen.parser import coe_postprocess, parse_decision, structured_postprocess
from mtsql.gen.prompt import make_prompter
from mtsql.state import assembler, summary
from mtsql.llm.client import LLMClient
from mtsql.pipeline.trace import TraceWriter
from mtsql.state.dialogue import DialogueState
from mtsql.state import sql_state as sql_state_mod


def _generate(llm, messages, max_tokens):
    """Legacy-compatible retry: empty responses retry with shrinking budget. A context-overflow
    (prompt near the model's max len, e.g. ds7b's 4096) shrinks the output budget once; if the
    prompt alone overflows, the turn degrades to '' (-> 'SELECT *' fallback) instead of killing
    the whole run."""
    budget, resp = max_tokens, None
    while not resp:
        try:
            resp = llm.chat(messages, max_tokens=budget)
        except RuntimeError as e:
            if 'maximum context length' in str(e) and budget > 150:
                budget = 150
                continue
            if getattr(llm, 'prefill', None):
                raise
            return ''
        # Halve, don't step by 50: a reasoning model that burns its whole budget inside <think>
        # returns EMPTY content, and a -50 step retried 4000->200 as ~76 full generations
        # (measured: one 27B turn stalled 2.9h that way). Halving caps it at ~5 attempts.
        budget //= 2
        if budget <= 200:
            break
    return resp or ''


def _exec_summary(sql, ex, max_rows=3, max_cols=8, cell=40):
    """history_mode='exec': carry the previous SQL PLUS what it actually returned on the database.

    Every other history representation re-reads the model's own text; this one is the only route
    whose context contains evidence from outside the model. Kept short on purpose (3 rows) — the
    point is the SHAPE of the result (how many rows, which columns), not the data."""
    if getattr(ex, 'status', 'error') != 'ok':
        return f'{sql}\n-- execution failed: {(getattr(ex, "error", "") or "unknown error")[:200]}'
    cols = list(ex.columns or [])
    head = ', '.join(str(c) for c in cols[:max_cols]) + (', …' if len(cols) > max_cols else '')
    n = ex.n_rows
    if not n:
        return f'{sql}\n-- returned 0 rows; columns: {head}'
    body = '\n'.join('--   ' + ' | '.join(str(v)[:cell] for v in r[:max_cols])
                     for r in list(ex.rows)[:max_rows])
    more = f'\n--   … {n - max_rows} more rows' if n > max_rows else ''
    return f'{sql}\n-- returned {n} rows; columns: {head}\n{body}{more}'


_REPAIRER = {}

def _repairer(cfg):
    if cfg.dataset not in _REPAIRER:
        from mtsql.repair import Repairer
        _REPAIRER[cfg.dataset] = Repairer(cfg.dataset)
    return _REPAIRER[cfg.dataset]


def _gold_plan(gold_sql):
    """Render gold SQL as the structured-plan history block (same format as SFT training data,
    so gold-history eval matches what B0 was trained on; also the standard teacher-forcing analog
    for the base model)."""
    from mtsql.state import sql_state as _S
    st = _S.extract(gold_sql)
    if st.agg == 'count':
        need = 'quantity (count)'
    elif st.sel_star:
        need = 'whole-entity'
    else:
        need = f"attrs ({', '.join(st.sel_cols) if st.sel_cols else '-'})"
    tabs = ', '.join(st.tables) if st.tables else '-'
    proj = '* (whole entity)' if st.sel_star else (', '.join(st.sel_cols) or 'COUNT')
    return (f'INTENT: {need}\nOPERATION: SCRATCH\nLINK: tables=[{tabs}]\n'
            f'PROJECTION: {proj}\nSQL: {gold_sql}')


_SCH = {}
_PRUNE_CACHE = {}
def _SCHEMA_CACHE(dataset):
    """{db: {'tab_cols':{table:set(cols)}, 'fk':set((a,b))}} for e042 pruning; from tables.json."""
    if dataset not in _SCH:
        import json as _json
        out = {}
        for db in _json.load(open(f'data/{dataset}/tables.json', encoding='utf-8')):
            tabs = [t.lower() for t in db['table_names_original']]
            tc = {t: set() for t in tabs}
            cols = db['column_names_original']
            for ti, cn in cols:
                if ti >= 0:
                    tc[tabs[ti]].add(cn.lower())
            fk = set()
            for a, b in db['foreign_keys']:
                fk.add((tabs[cols[a][0]], tabs[cols[b][0]]))
                fk.add((tabs[cols[b][0]], tabs[cols[a][0]]))
            out[db['db_id']] = {'tab_cols': tc, 'fk': fk}
        _SCH[dataset] = out
    return _SCH[dataset]


def _result_preview(sql, db, dataset):
    """e224 H:上一轮 SQL 在原库上的执行结果预览(行数、列名、前 3 行;单元格截断)。"""
    r = executor.run(sql or '', db_path(dataset, db))
    if r.status != 'ok': return ''
    n = len(r.rows or []); cols = ', '.join(r.columns or [])
    rows = '; '.join('(' + ', '.join(str(v)[:30] for v in row) + ')' for row in (r.rows or [])[:3])
    return (f'The SQL of your previous answer returned {n} row(s) with columns ({cols})' +
            (f'; first rows: {rows}{" ..." if n > 3 else ""}' if n else '') + '.\n')


_OPD = None
_OCDESC = {'W+': 'adds a WHERE condition', 'W-': 'removes a WHERE condition', 'W~': 'changes (replaces) a WHERE condition',
           'S': 'changes the SELECT list', 'A': 'changes the aggregation in the SELECT list', 'G': 'changes the GROUP BY / HAVING part',
           'O': 'changes the ORDER BY / LIMIT part', 'SET': 'adds a set operation (UNION / INTERSECT / EXCEPT or NOT IN)',
           'J': 'uses a different set of tables', 'N': 'adds a nested subquery', 'SCRATCH': 'is a new query that shares no table with the previous one',
           'SAME': 'is the same as the previous query'}


def _oracle_hint(mode, prev_gold, cur_gold):
    """e248 上界诊断:由相邻两轮 gold 的 AST 差分生成提示(只用于测"操作判定若完全正确能带来多少")。"""
    global _OPD
    if _OPD is None:
        import importlib.util as _iu
        _sp = _iu.spec_from_file_location('e248_opdiff', 'src/experiments/e248_ops_check/opdiff.py'); _OPD = _iu.module_from_spec(_sp); _sp.loader.exec_module(_OPD)
    if mode in ('sel', 'link'):                                 # e249:"怎么写"成分的上界(gold SELECT 列表 / gold 用到的表与列)
        return _oracle_schema_hint(mode, cur_gold)
    L = _OPD.diff(_OPD.comp(prev_gold), _OPD.comp(cur_gold))
    if L is None: return ''
    if mode == 'op7':
        return f'Hint: relative to the previous question, the OPERATION of the current question is {_OPD.op7(L)[0]}.\n'
    order = ['SCRATCH', 'SAME', 'W+', 'W-', 'W~', 'S', 'A', 'G', 'O', 'SET', 'J', 'N']
    return ('Hint: compared with the correct query of the previous question, the correct query of the current question ' +
            '; '.join(_OCDESC[x] for x in order if x in L) + '.\n')


def _oracle_schema_hint(mode, gold):
    """e249 上界诊断:gold 的 SELECT 列表('sel')或用到的表与列('link'),别名还原为表名。"""
    import sqlglot
    from sqlglot import exp
    try: t = sqlglot.parse_one((gold or '').replace('"', "'"), read='sqlite')
    except Exception: return ''
    if t is None: return ''
    for sel in t.find_all(exp.Select):
        tabs = [tb for tb in sel.find_all(exp.Table) if tb.find_ancestor(exp.Select) is sel]
        al = {(tb.alias_or_name or tb.name).lower(): tb.name for tb in tabs}
        for c in sel.find_all(exp.Column):
            if c.find_ancestor(exp.Select) is not sel: continue
            if c.table: c.set('table', exp.to_identifier(al.get(c.table.lower(), c.table)))
            elif len(tabs) == 1: c.set('table', exp.to_identifier(tabs[0].name))
    if mode == 'sel':
        top = t if isinstance(t, exp.Select) else next(t.find_all(exp.Select), None)
        if top is None: return ''
        cols = ', '.join(e.sql(dialect='sqlite') for e in top.expressions)
        return f'Hint: the SELECT list of the correct query for the current question is: {cols}.\n'
    T = sorted({tb.name for tb in t.find_all(exp.Table)}, key=str.lower)
    C = sorted({f'{c.table}.{c.name}' if c.table else c.name for c in t.find_all(exp.Column) if not isinstance(c.this, exp.Star)}, key=str.lower)
    return f'Hint: the correct query for the current question uses tables: {", ".join(T)}; columns: {", ".join(C) or "(none)"}.\n'


_PH = {}


def _pool_hint(cfg, did, j, own_sql, db):
    """e236:池对上一轮(j-1)的选中 SQL 与本链上一轮 SQL 执行结果不同时,返回提示段;否则 ''。"""
    path = cfg.prev_hint_pool
    if path not in _PH:
        _PH[path] = {(str(x['dialog_id']), int(x['turn_id'])): x['sql'] for x in map(json.loads, open(path, encoding='utf-8'))}
    ps = _PH[path].get((did, j - 1))
    if not ps: return ''
    a, b = executor.run(own_sql or '', db_path(cfg.dataset, db)), executor.run(ps, db_path(cfg.dataset, db))
    if b.status != 'ok': return ''
    key = lambda r: sorted(sorted(map(repr, row)) for row in (r.rows or [])) if r.status == 'ok' else None
    if key(a) == key(b): return ''
    def desc(r):
        if r.status != 'ok': return 'fails to run'
        n = len(r.rows or []); rows = '; '.join('(' + ', '.join(str(v)[:30] for v in row) + ')' for row in (r.rows or [])[:3])
        return f'returns {n} row(s)' + (f', first rows: {rows}{" ..." if n > 3 else ""}' if n else '')
    return ('Note on the previous question: most other solvers answered it with this SQL, which ' + desc(b) + ':\n' + ps +
            '\nYour previous SQL ' + desc(a) + '. Before answering the current question, decide which reading of the previous question is correct, '
            'and build the current query on the correct one.\n')


def _run_turn(cfg, llm, prompter, state, i, dlg, j, independent=False, traces=None):
    """One turn: generate, post-process, commit to `state`, return the trace. (e184:从 _run_dialog 原样抽出;
    independent=True 时本轮不给此前各轮答案——结构化链 / 两步规划 / 编辑式 / 链式改写各自的独立模式)"""
    did = str(i)
    db = dlg['database_id']
    turn = dlg['interaction'][j]
    from mtsql.planning import transition as _trk
    _trk._TLS.cur_key = f'{did}|{j}'                      # e284:上界示例按 对话|轮 定位
    q = turn['utterance']
    keep = None
    if getattr(cfg, 'schema_prune', ''):        # e042 layer-B schema pruning
        from experiments.e042_density import prune as _prune
        inter = state.interaction(current_utterance=q)
        sch = _SCHEMA_CACHE(cfg.dataset)[db]
        prev = [c.pred_sql for c in state.commits]
        if cfg.schema_prune == 'oracle':
            keep = _prune.oracle_keep(turn['query'])
        elif cfg.schema_prune == 'llm':
            keep = _prune.llm_keep(llm, db, sch['tab_cols'], inter, prev, None, _PRUNE_CACHE)
        else:
            keep = _prune.heuristic_keep(inter, sch['tab_cols'], prev_sqls=prev)
    t0 = time.time()
    _own_fb = bool(getattr(cfg, 'exec_feedback', False)) and bool(state.commits) and not getattr(state, '_fb_note', '')
    if _own_fb:                                         # e190:本链自身执行反馈(sync_run 的 flag 模式另行设置)
        from mtsql.pipeline.exec_feedback import fb_note
        state._fb_note = fb_note(state.commits[-1].pred_sql, db, cfg.dataset)
    _wsql = independent == 'sql'                        # e196:只撤上一轮 SQL(保留其余历史与推理)
    state._withhold = bool(independent) and not _wsql   # e184:paradigms 读取
    state._withhold_sql = _wsql
    if getattr(cfg, 'gen_mode', ''):             # e103 第二批:非"分析后生成"的生成范式(可多次调用)
        from mtsql.gen import paradigms
        messages = None
        _swap = None
        if getattr(cfg, 'prev_hint_pool', '') and getattr(cfg, 'prev_hint_mode', 'note') == 'replace' and state.commits and not independent:
            if _pool_hint(cfg, did, j, state.commits[-1].pred_sql, db):     # e236b:范式链——生成本轮时临时把上一轮记录换成池的 SQL
                import re as _re5, dataclasses as _dc
                _ps = _PH[cfg.prev_hint_pool][(did, j - 1)]; _c = state.commits[-1]; _q = _c.carried_text or ''
                _ms = list(_re5.finditer(r'(?im)^\s*SQL\s*:\s*.*$', _q))
                _swap = _c
                state.commits[-1] = _dc.replace(_c, pred_sql=_ps, carried_text=(_q[:_ms[-1].start()] + 'SQL: ' + _ps + _q[_ms[-1].end():]) if _ms else _ps)
        try:
            response = paradigms.generate(cfg, llm, prompter, state, db, q, _SCHEMA_CACHE(cfg.dataset)[db])
        finally:
            if _swap is not None: state.commits[-1] = _swap
    else:
        _inter = state.interaction(current_utterance=q)
        if independent and state.commits:
            _inter[-1]['_withhold_sql' if _wsql else '_withhold'] = True   # e184 独立模式 / e196 只撤上一轮 SQL
        if getattr(cfg, 'prev_hint_pool', '') and state.commits and not independent:          # e236
            _h = _pool_hint(cfg, did, j, state.commits[-1].pred_sql, db)
            if _h and getattr(cfg, 'prev_hint_mode', 'note') == 'replace':   # e236b:只在分歧时把上一轮历史的 SQL 行换成池的 SQL
                import re as _re4
                _ps = _PH[cfg.prev_hint_pool][(did, j - 1)]
                _q = _inter[-2].get('query', '') or ''
                _ms = list(_re4.finditer(r'(?im)^\s*SQL\s*:\s*.*$', _q))
                _inter[-2] = dict(_inter[-2], query=(_q[:_ms[-1].start()] + 'SQL: ' + _ps + _q[_ms[-1].end():]) if _ms else (_q + '\nSQL: ' + _ps))
            else:
                _inter[-1]['_alt'] = _h
        if getattr(cfg, 'hist_result_preview', False) and state.commits and not independent:   # e224 H
            _inter[-1]['_res'] = _result_preview(state.commits[-1].pred_sql, db, cfg.dataset)
        if getattr(cfg, 'oracle_op_hint', '') and state.commits and not independent and j > 0:   # e248 上界(泄漏 gold)
            _inter[-1]['_res'] = _inter[-1].get('_res', '') + _oracle_hint(cfg.oracle_op_hint, dlg['interaction'][j - 1]['query'], dlg['interaction'][j]['query'])
        if getattr(state, '_fb_note', '') and state.commits:
            _inter[-1]['_fb'] = state._fb_note          # e188:上一轮 SQL + 执行结果反馈(门控开火时)
        messages = (prompter.build(db, _inter, keep_tables=keep)
                    if keep is not None else prompter.build(db, _inter))
        response = _generate(llm, messages, cfg.max_tokens)
        if getattr(cfg, 'exec_check', False) and cfg.prompt_mode == 'structured':   # e289:执行核对 —— 初稿经确定性核对开火时,把核对报告给模型、让其修改或保留
            from mtsql.gen.exec_check import report as _xr, INSTR as _xi
            _draft = structured_postprocess(response, db_path(cfg.dataset, db, testsuite=True))
            _iss, _rep = _xr(_draft, q, db_path(cfg.dataset, db))
            if _iss:
                _r2 = _generate(llm, messages + [{'role': 'assistant', 'content': response}, {'role': 'user', 'content': _rep + _xi}], cfg.max_tokens)
                if structured_postprocess(_r2, db_path(cfg.dataset, db, testsuite=True)): response = _r2
        if getattr(cfg, 'first_skel_twostage', False) and j == 0 and cfg.prompt_mode == 'structured':   # e264:DAIL 式两阶段(首轮)
            import mtsql.planning.transition as _TRm
            _pre = structured_postprocess(response, db_path(cfg.dataset, db, testsuite=True))
            if _pre:
                _TRm._TLS.first_skel_ref = _pre
                _TRm._TLS.first_skel_mode = getattr(cfg, 'first_skel_mode', 'jaccard')   # e266:'role' = Role-State 同构
                try:
                    messages = (prompter.build(db, _inter, keep_tables=keep) if keep is not None else prompter.build(db, _inter))
                    response = _generate(llm, messages, cfg.max_tokens)
                finally:
                    _TRm._TLS.first_skel_ref = None
        _ib = getattr(cfg, 'lesson_intent_follow', '')
        if _ib and state.commits and not independent:  # e222:追问轮首轮化——INTENT 重述按首轮方式检索经验,带教训重生成
            import re as _re
            from mtsql.gen.structured import _lesson_block
            _m = _re.search(r'(?im)^\s*INTENT\s*:\s*(.+)$', _re.sub(r'(?s)^.*</think>', '', response or ''))
            if _m:
                _blk = _lesson_block(_ib, db, '', _m.group(1).strip(), int(getattr(cfg, 'lesson_k', 3) or 3))
                if _blk:
                    _inter[-1]['_intent_lesson'] = ('The current question, restated on its own: ' + _m.group(1).strip() + '\n' + _blk)
                    messages = (prompter.build(db, _inter, keep_tables=keep)
                                if keep is not None else prompter.build(db, _inter))
                    response = _generate(llm, messages, cfg.max_tokens)
    if _own_fb:
        state._fb_note = ''
    vdb = db_path(cfg.dataset, db, testsuite=True)
    decision = edits_block = None
    assembled = diverged = False
    asm_err = ''
    if cfg.prompt_mode in ('structured', 'plain', 'frame'):
        sql = structured_postprocess(response, vdb)
        if cfg.component_edit:              # e008b BINDING: assembler realizes inherit turns
            decision, edits_block = parse_decision(response)
            prev_sql = state.commits[-1].pred_sql if (state.commits and not independent) else None
            if decision == 'inherit' and prev_sql:
                ops = assembler.parse_edits(edits_block)
                asm_sql, asm_err = assembler.assemble(prev_sql, ops)
                if asm_sql and getattr(cfg, 'asm_exec_fallback', False):   # e256:组装结果执行失败、模型 SQL 可执行 → 用模型 SQL
                    if executor.run(asm_sql, vdb).status != 'ok' and sql and executor.run(sql, vdb).status == 'ok':
                        asm_err = (asm_err or '') + ' | exec-fallback'; asm_sql = None
                if asm_sql:
                    assembled = True
                    diverged = (' '.join(asm_sql.lower().split())
                                != ' '.join(sql.lower().split()))
                    sql = asm_sql               # the state, not the model, produces the SQL
    else:
        sql = coe_postprocess(response, prompter.static, vdb)
    snapped = False
    if cfg.value_snap:
        from mtsql.schema.value_index import build_value_map, snap_literals
        s2 = snap_literals(sql, build_value_map(db_path(cfg.dataset, db)))
        snapped = s2 != sql
        sql = s2
    rep_info = None
    if getattr(cfg, 'online_repair', False):    # e030: repair before commit -> fixes propagate
        sql0 = sql
        sql, rep_info = _repairer(cfg).repair(sql, db)
        if getattr(cfg, 'history_repair', False) and sql != sql0:
            # e030b: make the repair visible downstream — replace the LAST 'SQL:' line of the
            # carried response (history carries the response text, not pred_sql; without this
            # the repair never reaches later turns — e030's lesson)
            import re as _re
            ms = list(_re.finditer(r'(?im)^\s*SQL\s*:\s*.*$', response))
            if ms:
                m = ms[-1]
                response = response[:m.start()] + 'SQL: ' + sql + response[m.end():]
            else:
                response = response + '\nSQL: ' + sql
    if getattr(cfg, 'chain_shape_fix', False) and sql:    # e178:写入历史前的形状修正(AST)
        from mtsql.gen.shape_fix import fix as _sfix
        _s2 = _sfix(sql)
        if _s2 != sql:
            import re as _re3
            _ms = list(_re3.finditer(r'(?im)^\s*SQL\s*:\s*.*$', response))
            if _ms:
                response = response[:_ms[-1].start()] + 'SQL: ' + _s2 + response[_ms[-1].end():]
            sql = _s2
    slot_info = None
    if cfg.slot_value:                  # L1: execution-grounded value-domain slot repair
        from mtsql.slots import value_slot
        dbp = db_path(cfg.dataset, db)
        sql, slot_info = value_slot.intervene(sql, dbp, dbp)
    # e011: ONLINE within-turn K candidates from the SAME committed history (temp>0),
    # recorded for a RELIABLE oracle (unlike the offline cross-trajectory pool). The greedy
    # (temp0) sql above stays the committed pick -> history unaffected.
    cand_sqls = []
    if cfg.n_candidates > 1:
        outs = llm.sample(messages, n=cfg.n_candidates, max_tokens=cfg.max_tokens,
                          temperature=cfg.cand_temperature)
        for r in outs:
            cs = (structured_postprocess(r, vdb) if cfg.prompt_mode == 'structured'
                  else coe_postprocess(r, prompter.static, vdb))
            if cs:
                cand_sqls.append(cs)
    st = sql_state_mod.extract(sql)
    ex = executor.run(sql, db_path(cfg.dataset, db))
    if cfg.history_mode == 'state':         # e008a/b: carry committed STATE, not prose
        carried = summary.render(st.to_dict(), sql)
    elif cfg.history_mode == 'exec':        # carry the SQL + what it actually returned
        carried = _exec_summary(sql, ex)
    else:
        carried = response                  # carry the full reasoning trace as history
    if getattr(cfg, 'history_source', 'predicted') == 'gold':
        carried = _gold_plan(turn['query'])         # teacher forcing: history = gold, not pred
    state.commit(j, q, sql, carried, st)
    trace = {
        'dialog_id': did, 'turn_id': j, 'n_turns': 1 if getattr(cfg, 'first_turn_only', False) else len(dlg['interaction']),   # e234
        'db_id': db, 'question': q, 'gold': turn['query'],
        'pred_sql': sql, 'response': response,
        'sql_state': st.to_dict(),
        'exec': {'status': ex.status, 'n_rows': ex.n_rows,
                 'columns': ex.columns, 'error': ex.error},
        'history_policy': 'predicted', 'prompt_mode': cfg.prompt_mode,
        'proj_conv': cfg.proj_conv, 'value_snapped': snapped,
        'decision': decision, 'assembled': assembled, 'diverged': diverged,
        'asm_err': asm_err, 'history_mode': cfg.history_mode,
        'slot': slot_info, 'candidates': cand_sqls, 'online_repair': rep_info,
        'latency_s': round(time.time() - t0, 2),
    }
    if traces is not None:
        traces.write_turn(trace)
    print(f'[{i}-{j}] {db}  exec={ex.status}/{ex.n_rows}  :: {q[:46]}')
    trace['independent'] = independent if isinstance(independent, str) else bool(independent)
    return trace


def _run_dialog(cfg, llm, prompter, traces, i, dlg):
    """One dialogue end-to-end. Owns its DialogueState; shares only the locked TraceWriter, so
    dialogs are safe to run concurrently (turns inside stay ordered — predicted history)."""
    did = str(i)
    db = dlg['database_id']
    from mtsql.planning import transition as _tr
    _tr._TLS.exclude_db = db if getattr(cfg, 'retrieval_exclude_same_db', False) else None   # e147
    _rp = getattr(cfg, 'retrieval_partition', '')                                            # e272:'g/n' 只用第 g 组 train 库
    _tr._TLS.partition = tuple(int(x) for x in _rp.split('/')) if _rp else None
    _sd = getattr(cfg, 'same_db_oracle', '')                                                 # e285:上界 —— 允许同库其他对话的 gold 示例
    if _sd:
        _nz = lambda s: ' '.join((s or '').lower().split()).rstrip(';').strip()
        _tr._TLS.exclude_db = None
        _tr._TLS.excl = (_sd, {_nz(t['utterance']) for t in dlg['interaction']}, {_nz(t['query']) for t in dlg['interaction']})
    else:
        _tr._TLS.excl = None
    state = DialogueState(dialog_id=did, db_id=db)
    dlg_traces = []
    for j, turn in enumerate(dlg['interaction']):
        if j > 0 and getattr(cfg, 'first_turn_only', False): break      # e234
        dlg_traces.append(_run_turn(cfg, llm, prompter, state, i, dlg, j, traces=traces))
    traces.finish_dialog(did, dlg_traces)          # only a COMPLETE dialog counts as done


def run(cfg):
    cfg.snapshot()
    if getattr(cfg, 'demo_drop', ''):                      # e330:检索示例池剔除集
        import json as _jd
        from mtsql.planning import transition as _trd
        _trd._DROP = set(_jd.load(open(cfg.demo_drop, encoding='utf-8')))
    split = getattr(cfg, 'split', 'dev')
    dev = load_dialogues(cfg.dataset, split)
    if getattr(cfg, 'dialog_ids', ''):              # e147:按下标取子集(train 镜像集)
        _ids = json.load(open(cfg.dialog_ids))
        dev = [dev[i] for i in _ids]
    if cfg.max_dialogs > 0:
        dev = dev[:cfg.max_dialogs]
    prompter = make_prompter(cfg)
    llm = LLMClient(cfg.model, cfg.base_url, cfg.api_key, think=getattr(cfg, 'think', False))
    if getattr(cfg, 'think_prefill', '') or getattr(cfg, 'think_prefill_follow', ''): llm.prefill = (cfg.think_prefill, cfg.think_prefill_follow)   # e340
    traces = TraceWriter(cfg.run_dir)
    print(f'[mtsql] run={cfg.run_name} dataset={cfg.dataset} model={cfg.model} '
          f'mode={cfg.prompt_mode} proj_conv={cfg.proj_conv} dialogs={len(dev)}')

    wall_start = time.time()          # end-to-end wall-clock for THIS invocation (excludes resume)
    todo = [(i, dlg) for i, dlg in enumerate(dev) if not traces.is_done(str(i))]
    n_workers = max(1, getattr(cfg, 'n_workers', 1))
    print(f'[mtsql] {len(todo)} dialogs to generate, n_workers={n_workers}')
    def _safe(a):
        # one dialog's failure must not kill the run: it stays incomplete -> resume regenerates it
        try:
            _run_dialog(cfg, llm, prompter, traces, *a)
        except Exception as e:
            print(f'[mtsql] dialog {a[0]} FAILED (will resume): {str(e)[:140]}')
    if n_workers == 1:
        for item in todo:
            _safe(item)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_safe, todo))

    health = {'state': 'checking_completeness', 'expected_dialogues': len(dev),
              'completed_dialogues': sum(traces.is_done(str(i)) for i in range(len(dev))),
              'empty_sql_turns': sum(not (t.get('pred_sql') or '').strip() for t in traces.all_turns())}
    try:
        traces.assert_complete(dev, first_turn_only=getattr(cfg, 'first_turn_only', False))
    except RuntimeError as exc:
        health.update(state='incomplete', error=str(exc))
        write_json(f'{cfg.run_dir}/generation_health.json', health, indent=2)
        raise
    health['state'] = 'complete'
    write_json(f'{cfg.run_dir}/generation_health.json', health, indent=2)

    # single-writer pred.sql, rebuilt from complete traces (no append corruption possible)
    pred_path = write_predictions(cfg, len(dev))
    wall_seconds = round(time.time() - wall_start, 1)   # this invocation's wall-clock (gen+exec loop)
    if split == 'dev':
        from mtsql.evaluation.official import evaluate  # deferred: legacy import
        metrics = evaluate(cfg, dev, pred_path)
    else:                                               # train mining: no testsuite for train DBs
        metrics = {'note': f'split={split}: official eval skipped; label errors offline '
                           f'via main-db denotation vs gold'}
    metrics['timing'] = timing_summary(cfg)             # generation cost (per-turn latency, from traces)
    metrics['timing']['wall_seconds_this_run'] = wall_seconds
    metrics['timing']['wall_minutes_this_run'] = round(wall_seconds / 60, 1)
    metrics['timing']['n_workers'] = n_workers
    # Under concurrency sec_per_turn is the per-REQUEST latency (what the GPU spends on one turn);
    # throughput is wall/turns. They coincide only at n_workers=1 — always compare like with like.
    n_t = metrics['timing']['n_turns'] or 1
    metrics['timing']['effective_sec_per_turn'] = round(wall_seconds / n_t, 2)
    metrics['config'] = {'model': cfg.model, 'prompt_mode': cfg.prompt_mode,
                         'proj_conv': cfg.proj_conv, 'n_dialogs': len(dev)}
    write_json(f'{cfg.run_dir}/metrics.json', metrics, indent=2)
    print(f'[mtsql] metrics: {metrics}')
    return metrics


def timing_summary(cfg):
    """Generation wall-clock from per-turn latencies (resume-safe; excludes evaluation)."""
    traces = TraceWriter(cfg.run_dir)
    lat = [t.get('latency_s', 0.0) for t in traces.all_turns()]
    n = len(lat) or 1
    total = sum(lat)
    return {'n_turns': len(lat), 'gen_seconds': round(total, 1),
            'sec_per_turn': round(total / n, 2),
            'gen_minutes': round(total / 60, 1)}


def write_predictions(cfg, n_dialogs):
    from collections import defaultdict
    traces = TraceWriter(cfg.run_dir)
    by_dlg = defaultdict(dict)
    for t in traces.all_turns():
        by_dlg[int(t['dialog_id'])][t['turn_id']] = t['pred_sql']
    path = f'{cfg.run_dir}/pred.sql'
    with open(path, 'w', encoding='utf-8') as f:
        for i in range(n_dialogs):
            if i > 0:
                f.write('\n')
            turns = by_dlg.get(i, {})
            for j in sorted(turns):
                sql = turns[j]
                f.write((sql if sql.strip() else 'SELECT *') + '\n')
    return path
