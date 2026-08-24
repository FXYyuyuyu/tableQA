"""The per-dialogue loop: predicted history, single primary generation (M0/M1), traces, resume.

Cost profile: 1 LLM call per turn (+ rare empty-response retries) — deliberately in the same
cost class as single-pass SOTA systems; the brute-force candidate paradigm netted ~0 here
(docs/RESEARCH_LEDGER.md).

Dialogs run concurrently (cfg.n_workers): each owns its DialogueState and only its turns are
ordered, so nothing is shared but the (locked) TraceWriter."""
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
            return ''
        budget -= 50
        if budget <= 200:
            break
    return resp or ''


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


def _run_dialog(cfg, llm, prompter, traces, i, dlg):
    """One dialogue end-to-end. Owns its DialogueState; shares only the locked TraceWriter, so
    dialogs are safe to run concurrently (turns inside stay ordered — predicted history)."""
    did = str(i)
    db = dlg['database_id']
    state = DialogueState(dialog_id=did, db_id=db)
    dlg_traces = []
    for j, turn in enumerate(dlg['interaction']):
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
        messages = (prompter.build(db, state.interaction(current_utterance=q), keep_tables=keep)
                    if keep is not None else prompter.build(db, state.interaction(current_utterance=q)))
        t0 = time.time()
        response = _generate(llm, messages, cfg.max_tokens)
        vdb = db_path(cfg.dataset, db, testsuite=True)
        decision = edits_block = None
        assembled = diverged = False
        asm_err = ''
        if cfg.prompt_mode in ('structured', 'plain', 'frame'):
            sql = structured_postprocess(response, vdb)
            if cfg.component_edit:              # e008b BINDING: assembler realizes inherit turns
                decision, edits_block = parse_decision(response)
                prev_sql = state.commits[-1].pred_sql if state.commits else None
                if decision == 'inherit' and prev_sql:
                    ops = assembler.parse_edits(edits_block)
                    asm_sql, asm_err = assembler.assemble(prev_sql, ops)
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
        else:
            carried = response                  # carry the full reasoning trace as history
        if getattr(cfg, 'history_source', 'predicted') == 'gold':
            carried = _gold_plan(turn['query'])         # teacher forcing: history = gold, not pred
        state.commit(j, q, sql, carried, st)
        trace = {
            'dialog_id': did, 'turn_id': j, 'n_turns': len(dlg['interaction']),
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
        traces.write_turn(trace)
        dlg_traces.append(trace)
        print(f'[{i}-{j}] {db}  exec={ex.status}/{ex.n_rows}  :: {q[:46]}')
    traces.finish_dialog(did, dlg_traces)          # only a COMPLETE dialog counts as done


def run(cfg):
    cfg.snapshot()
    split = getattr(cfg, 'split', 'dev')
    dev = load_dialogues(cfg.dataset, split)
    if cfg.max_dialogs > 0:
        dev = dev[:cfg.max_dialogs]
    prompter = make_prompter(cfg)
    llm = LLMClient(cfg.model, cfg.base_url, cfg.api_key, think=getattr(cfg, 'think', False))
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
