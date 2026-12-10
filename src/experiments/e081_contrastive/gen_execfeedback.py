#!/usr/bin/env python3
"""e083 (plan A): EXECUTION-GROUNDED REGENERATION.

Every other intervention tested in e081 only re-arranged the model's input - same information, read
in a different order - so decorrelation always came at the cost of accuracy (r = +0.845 between
error-agreement and standalone TS). This one ADDS information the model never had: what its own
draft actually returns from the database.

  stage 1  draft SQL, exactly the e055 configuration (think + transition retrieval k=6)
  stage 2  execute the draft, hand the model the REAL result table (column names, head rows, total
           row count - or the error text), and ask whether it answers the current question; keep it
           or rewrite it

Causal throughout: the dialogue history is this run's own FINAL SQL from earlier turns, never gold.
Full responses for both stages are persisted so the run can be re-analysed.
"""
import argparse, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql import executor
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals

CHECK_SYS = (
    'You verify a draft SQL query against what it ACTUALLY returned from the database. '
    'You are given the dialogue, the current question, the draft query, and its real execution '
    'result. Judge from the RESULT, not only from the SQL text.'
)


def render_result(sql, db, k=5):
    e = executor.run(sql or '', db)
    if e.status != 'ok':
        return f'EXECUTION ERROR: {e.error[:200]}'
    if not e.rows:
        return f'columns: {" | ".join(e.columns)}\n(0 rows - the query returned nothing)'
    head = '\n'.join(' | '.join(r) for r in e.rows[:k])
    more = f'\n... total {len(e.rows)} rows' if len(e.rows) > k else f'\n(total {len(e.rows)} rows)'
    return f'columns: {" | ".join(e.columns)}\n{head}{more}'


def check_prompt(db, hist, question, draft, result):
    h = ''
    if hist:
        h = 'Dialogue so far:\n' + '\n'.join(
            f'Q{i+1}: {x["q"]}\nSQL{i+1}: {x["sql"]}' for i, x in enumerate(hist)) + '\n\n'
    return [{'role': 'system', 'content': CHECK_SYS},
            {'role': 'user', 'content':
             f'Database: {db}\n\n{h}CURRENT question: {question}\n\n'
             f'Draft SQL:\n{draft}\n\n'
             f'What this draft ACTUALLY returned:\n{result}\n\n'
             'Look at the actual result. Does it answer the CURRENT question - the right columns, '
             'the right granularity, the right rows?\n'
             'Signs of a wrong draft: it outputs columns the question did not ask for, or misses one '
             'it did; it returns every row when the question asks for one specific thing; it is '
             'empty although the question implies matches exist; rows are duplicated because of a '
             'spurious join; it aggregates when the question asks for a list (or the reverse).\n'
             'If the draft is right, keep it. Otherwise write a corrected query.\n'
             'Output the final query on one line starting with "SQL: ".'}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--out', default='src/runs/e083_execfeedback')
    a = ap.parse_args()
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti), t in ref.items(): by[d][ti] = t
    os.makedirs(a.out, exist_ok=True)

    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=a.out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=True)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql

    fails = [0]
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')

    def run_dialog(d):
        recs = []; hist = []          # hist entries: {q, sql, resp} - resp is the STAGE-1 response
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            # ---- stage 1: draft ----
            try:
                r1 = llm.chat(pm.build(db, inter), max_tokens=4000, think=True)
            except Exception:
                fails[0] += 1; r1 = ''
            draft = snap(structured_postprocess(r1, VDB(db)), db) if r1 else ''
            # ---- stage 2: execution-grounded check ----
            result = render_result(draft, db) if draft else 'EXECUTION ERROR: no query produced'
            final, r2 = draft, ''
            if draft:
                try:
                    r2 = llm.chat(check_prompt(db, hist, t['question'], draft, result),
                                  max_tokens=3000, think=True)
                except Exception:
                    fails[0] += 1; r2 = ''
                if r2:
                    cand = snap(structured_postprocess(r2, VDB(db)), db)
                    if cand: final = cand
            hist.append({'q': t['question'], 'sql': final, 'resp': r1})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'],
                         'pred_sql': final, 'draft_sql': draft, 'changed': final != draft,
                         'exec_shown': result[:500], 'response': r1, 'check_response': r2})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    n = ch = 0
    with open(os.path.join(a.out, 'traces.jsonl'), 'w', encoding='utf-8') as f, \
         ThreadPoolExecutor(max_workers=a.workers) as ex:
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1; ch += r['changed']
            f.flush()
            if n % 100 < len(recs):
                print(f'  {n}/1203  改写率 {100*ch/max(n,1):.1f}%  失败 {fails[0]}', flush=True)
                if fails[0] > 0.01 * 2 * n and n > 100:
                    print('  !! 失败率 >1%,中止'); break
    print(f'DONE n={n}  改写 {ch} ({100*ch/max(n,1):.1f}%)  失败 {fails[0]}  -> {a.out}/traces.jsonl',
          flush=True)


if __name__ == '__main__':
    main()
