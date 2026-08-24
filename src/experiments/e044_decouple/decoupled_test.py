#!/usr/bin/env python3
"""TWO-STAGE DECOUPLED inference (Rose-SQL thesis test the user pushed for). Stage 1 = PURE intent
understanding -> a structured QuerySpec (NO SQL). Stage 2 = mechanical SQL realization FROM the spec.
Decouples understanding from SQL generation. Compared to e017 one-pass (65.09) on the SAME turns.

Uses e017 pred-H history as context (isolates the decoupling effect on the current turn from cascade).

Usage: PYTHONPATH=src:. python src/experiments/e044_decouple/decoupled_test.py [--n 300]
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals

STAGE1_SYS = """You are a database query ANALYST. Given the schema, the dialogue history, and the CURRENT
question, output ONLY a structured QuerySpec describing WHAT the answer is — do NOT write any SQL.
Resolve ellipsis/coreference (these/it/that/there) using the history. Ground every element to EXACT
schema table.column names.
ANSWER: the exact columns/entity to return (or COUNT/AVG/... if a single value).
TABLES: every table needed, and for each join the exact `table.col = table.col` link.
FILTERS: each condition as `table.col <op> value` (use exact DB value casing when known).
GROUP/HAVING: grouping columns and any having-condition, or none.
ORDER/LIMIT: sort column + direction + top-k, or none.
SUBQUERY: if the answer needs an inner computed value (an average/max/count to compare against, or a
NOT IN / IN set), state the inner sub-result explicitly, else none.
Be exhaustive and precise about columns — this spec will be compiled to SQL by someone who cannot see
the question."""

STAGE2_SYS = """You are a SQL WRITER. Given a database schema and a precise QuerySpec, translate the
QuerySpec into ONE correct SQLite query. Follow the spec exactly — do not re-interpret the question
(you cannot see it). Output the SQL on one line starting with SELECT, prefixed by `SQL: `."""


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=300); a = ap.parse_args()
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(e017, key=lambda k: (int(k[0]), k[1]))
    import random; random.seed(7); keys = random.sample(keys, min(a.n, len(keys)))

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_dcpm',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_dcpm', exist_ok=True)
    pm = StructuredPrompter(cfg)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY_KEY', think=True)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try:
            return snap_literals(sql, _vm[db]) or sql
        except Exception:
            return sql

    schema_of = {}

    def run_turn(k):
        d, ti = k
        t = e017[k]; db, gold = t['db_id'], t['gold']
        inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']}
                 for j in range(ti) if j in by[d]] + [{'utterance': t['question']}]
        base_msgs = pm.build(db, inter)          # system+demos+schema+history+question
        if db not in schema_of:
            schema_of[db] = pm._pm.get_db_prompt(pm._args, db)
        try:
            # STAGE 1: understanding -> QuerySpec (swap system, keep schema+history+question)
            s1_msgs = [{'role': 'system', 'content': STAGE1_SYS}] + base_msgs[1:]
            spec = llm.chat(s1_msgs, max_tokens=1500)
            # STAGE 2: SQL from spec (fresh context: schema + spec only, NO question)
            s2_msgs = [{'role': 'system', 'content': STAGE2_SYS},
                       {'role': 'user', 'content': f'Database schema:\n{schema_of[db]}\n\nQuerySpec:\n{spec}\n\nSQL:'}]
            resp = llm.chat(s2_msgs, max_tokens=1500)
            sql = structured_postprocess(resp if 'SQL:' in resp else 'SQL: ' + resp,
                                         os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            sql = snap(sql, db)
        except Exception:
            sql = ''
        return k, bool(ex_correct(sql, gold, db)), bool(ex_correct(t['pred_sql'], gold, db))

    dc_ok = e017_ok = n = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, dok, eok in ex.map(run_turn, keys):
            n += 1; dc_ok += dok; e017_ok += eok
            if n % 50 == 0:
                print(f'  {n}/{len(keys)}: decoupled {100*dc_ok/n:.1f} vs e017 {100*e017_ok/n:.1f}', flush=True)
    print(f'\n=== {n} turns (pred-H context) ===')
    print(f'  TWO-STAGE decoupled : {100*dc_ok/n:.2f}')
    print(f'  e017 one-pass       : {100*e017_ok/n:.2f}   (Δ decoupled {100*(dc_ok-e017_ok)/n:+.2f})')


if __name__ == '__main__':
    main()
