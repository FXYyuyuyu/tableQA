#!/usr/bin/env python3
"""e051 (user Q1): does giving NL-only the prior turns' EXECUTION RESULT (denotation) instead of SQL text
fill the info gap on polluted turns? Tests on ALL polluted turns (>=1 prior wrong), two variants:
  gold-denot  = NL questions + each prior turn's GOLD-SQL result  (CEILING: is the result sufficient?)
  pred-denot  = NL questions + each prior turn's PRED-SQL result  (DEPLOYABLE reality)
vs NL-only (no prior), pred-H (wrong SQL text), gold-H (correct SQL text). If gold-denot ~ gold-H, the
DENOTATION is sufficient info (mechanism = get a reliable denotation); if gold-denot << gold-H, the SQL
STRUCTURE (not just the result) is what's needed.

Usage: PYTHONPATH=src:. python src/experiments/e051_denotation/denot_test.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from t2sql import executor
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals

RG_SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query, using
the database schema and the previous turns. The history gives each previous question and the ACTUAL RESULT
its answer returned (sample rows) — NOT any prior SQL. Treat the results as FACTS: when the current question
refers back ("these","those","them","the ones","of them"), it refers to the entities in the most recent
result. Re-derive the full query for the current question yourself. Reason inside <think> (INTENT, COREF,
CONSTRAINTS, PROJECTION), then output `SQL: ` and the final one-line SQLite query."""


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def result_str(sql, db, k=5):
    r = executor.run(sql or '', db)
    if r.status != 'ok':
        return '(no result)'
    if r.n_rows == 0:
        return '(empty)'
    body = '; '.join('(' + ', '.join(str(x) for x in row) + ')' for row in r.rows[:k])
    return f'{r.n_rows} rows: ' + body + (f' ...(+{r.n_rows-k})' if r.n_rows > k else '')


def main():
    pred = load('e017_think_qwen'); gold = load('e017_goldH_eval')
    nl = {}
    for l in open('src/runs/e043_nlonly_clean/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); nl[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    by = {}
    for (d, ti), t in pred.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(pred, key=lambda k: (int(k[0]), k[1]))

    def okp(k):
        return bool(ex_correct(pred[k]['pred_sql'], pred[k]['gold'], pred[k]['db_id']))

    def polluted(k):
        d, ti = k
        return any(not okp((d, j)) for j in range(ti) if (d, j) in pred)

    targets = [k for k in keys if polluted(k)]
    print(f'polluted turns: {len(targets)}', flush=True)

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e051',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e051', exist_ok=True)
    pm = StructuredPrompter(cfg)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY_KEY', think=True)
    _vm, schema_of = {}, {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try:
            return snap_literals(sql, _vm[db]) or sql
        except Exception:
            return sql

    def gen(k, use_gold):
        d, ti = k
        db = pred[k]['db_id']
        if db not in schema_of:
            schema_of[db] = pm._pm.get_db_prompt(pm._args, db)
        hist = []
        for j in range(ti):
            if j in by[d]:
                q = by[d][j]['question']
                src = gold.get((d, j), pred[(d, j)])['pred_sql'] if use_gold else pred[(d, j)]['pred_sql']
                hist.append(f"Q: {q}\nResult: {result_str(src, db)}")
        hb = ('Previous turns:\n' + '\n'.join(hist)) if hist else 'Previous turns: (none)'
        user = f"Database schema:\n{schema_of[db]}\n\n{hb}\n\nCURRENT question: {pred[k]['question']}\n\nOutput `SQL: `."
        try:
            resp = llm.chat([{'role': 'system', 'content': RG_SYSTEM}, {'role': 'user', 'content': user}], max_tokens=4000)
            sql = structured_postprocess(resp if 'SQL:' in resp else 'SQL: ' + resp,
                                         os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            return snap(sql, db)
        except Exception:
            return ''

    def run_turn(k):
        return k, gen(k, True), gen(k, False)

    out = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        done = 0
        for k, gd, pd in ex.map(run_turn, targets):
            out[k] = (gd, pd); done += 1
            if done % 50 == 0:
                print(f'  {done}/{len(targets)}', flush=True)

    def okn(k):
        return k in nl and bool(ex_correct(nl[k], pred[k]['gold'], pred[k]['db_id']))

    def okg(k):
        return k in gold and bool(ex_correct(gold[k]['pred_sql'], pred[k]['gold'], pred[k]['db_id']))

    n = len(targets)
    gd_ok = sum(bool(ex_correct(out[k][0], pred[k]['gold'], pred[k]['db_id'])) for k in targets)
    pd_ok = sum(bool(ex_correct(out[k][1], pred[k]['gold'], pred[k]['db_id'])) for k in targets)
    print(f'\n=== polluted turns ({n}) — Q1 denotation test ===')
    print(f'  pred-H (wrong SQL text) : {100*sum(okp(k) for k in targets)/n:.1f}')
    print(f'  NL-only (no prior)      : {100*sum(okn(k) for k in targets)/n:.1f}')
    print(f'  NL + PRED denotation    : {100*pd_ok/n:.1f}  (deployable)')
    print(f'  NL + GOLD denotation    : {100*gd_ok/n:.1f}  (CEILING: is result enough?)')
    print(f'  gold-H (correct SQL text): {100*sum(okg(k) for k in targets)/n:.1f}')
    json.dump({f'{k[0]}|{k[1]}': out[k] for k in targets}, open('/tmp/_e051/out.json', 'w'))


if __name__ == '__main__':
    main()
