#!/usr/bin/env python3
"""e047 RESULT-GROUNDED history candidate (user: refine the one orthogonal strategy = NL-only cascade-
immunity). NL-only re-derives from prior QUESTIONS (cascade-immune) but loses the factual anchors (exact
values, the actual entity set a pronoun refers to). This candidate keeps the cascade-immunity (NO prior
SQL/structure) but ADDS the prior turns' EXECUTION RESULTS (sample rows = facts) so referents resolve to
the real returned entities. Prior context = e017 pred-H results (isolates current-turn effect).

Measured 3 ways: (1) standalone vs e017 65.09 and vs NL-only; (2) ORACLE lift when added to the 7-pool
(the only thing that matters — a new candidate helps ONLY if orthogonal).

Usage: PYTHONPATH=src:. python src/experiments/e047_resultground/rg_test.py [--n 1203]
"""
import argparse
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
refers back ("these", "those", "them", "the ones", "of them"), it refers to the entities in the most recent
result. Re-derive the full query for the current question yourself from the schema; do not assume a prior
query structure. Reason inside <think>, covering INTENT, COREF (what any pronoun refers to, grounded in the
shown results), CONSTRAINTS, PROJECTION (whole-entity question -> SELECT *; "how many" -> COUNT), then output
`SQL: ` and the final one-line SQLite query."""

CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(t['dialog_id'], t['turn_id'])] = t
    return d


def result_str(sql, db, k=5):
    r = executor.run(sql or '', db)
    if r.status != 'ok':
        return '(no result)'
    if r.n_rows == 0:
        return '(empty)'
    cols = ', '.join(str(c) for c in r.columns) if r.columns else ''
    sample = r.rows[:k]
    body = '; '.join('(' + ', '.join(str(x) for x in row) + ')' for row in sample)
    more = f' ... (+{r.n_rows - k} more)' if r.n_rows > k else ''
    return (f'[{cols}] ' if cols else '') + body + more


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1203); a = ap.parse_args()
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(e017, key=lambda k: (int(k[0]), k[1]))[:a.n]
    runs = {c: load(c) for c in CONFIGS}
    nl = {}
    for l in open('src/runs/e043_nlonly_clean/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); nl[(t['dialog_id'], t['turn_id'])] = t['pred_sql']

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e047',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e047', exist_ok=True)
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

    def run_turn(k):
        d, ti = k
        t = e017[k]; db, gold = t['db_id'], t['gold']
        if db not in schema_of:
            schema_of[db] = pm._pm.get_db_prompt(pm._args, db)
        hist = []
        for j in range(ti):
            if j in by[d]:
                pj = by[d][j]
                hist.append(f"Q: {pj['question']}\nResult: {result_str(pj['pred_sql'], db)}")
        hb = ('Previous turns:\n' + '\n'.join(hist)) if hist else 'Previous turns: (none)'
        user = f"Database schema:\n{schema_of[db]}\n\n{hb}\n\nCURRENT question: {t['question']}\n\nOutput `SQL: `."
        msgs = [{'role': 'system', 'content': RG_SYSTEM}, {'role': 'user', 'content': user}]
        try:
            resp = llm.chat(msgs, max_tokens=4000)
            sql = structured_postprocess(resp if 'SQL:' in resp else 'SQL: ' + resp,
                                         os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            sql = snap(sql, db)
        except Exception:
            sql = ''
        return k, sql

    outs = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        done = 0
        for k, sql in ex.map(run_turn, keys):
            outs[k] = sql; done += 1
            if done % 200 == 0:
                print(f'  {done}/{len(keys)}', flush=True)

    rg_ok = e0_ok = nl_ok = 0
    orc7 = orc8 = 0                        # oracle over 7-pool vs 8-pool (7 + this)
    for k in keys:
        t = e017[k]; db, gold = t['db_id'], t['gold']
        rg = outs[k]
        rg_ok += ex_correct(rg, gold, db)
        e0_ok += ex_correct(t['pred_sql'], gold, db)
        nl_ok += ex_correct(nl.get(k, ''), gold, db)
        pool = [runs[c][k]['pred_sql'] for c in CONFIGS if k in runs[c]] + ([nl[k]] if k in nl else [])
        p7 = any(ex_correct(s, gold, db) for s in pool)
        orc7 += p7
        orc8 += (p7 or ex_correct(rg, gold, db))
    n = len(keys)
    print(f'\n=== {n} turns ===')
    print(f'  e017            : {100*e0_ok/n:.2f}')
    print(f'  NL-only         : {100*nl_ok/n:.2f}')
    print(f'  result-grounded : {100*rg_ok/n:.2f}')
    print(f'  ORACLE 7-pool   : {100*orc7/n:.2f}')
    print(f'  ORACLE 7-pool + RG (8): {100*orc8/n:.2f}   (orthogonal lift {100*(orc8-orc7)/n:+.2f}pp)')
    json.dump({f'{k[0]}|{k[1]}': v for k, v in outs.items()}, open('/tmp/_e047/outs.json', 'w'))


if __name__ == '__main__':
    main()
