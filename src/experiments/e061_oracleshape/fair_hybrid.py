#!/usr/bin/env python3
"""e061 FAIR-HYBRID(core4+cover) retrieval CEILING (box-embedding gate). Retrieve k=6 similar transitions but FILTER
to only those whose gold cur-SQL SHAPE == the current turn's GOLD shape (oracle). This is the ceiling of
perfect shape-aware retrieval (what box/order embeddings would approximate). If this does NOT beat plain
token-overlap e055 (66.33), a shape-aware retrieval system (box embeddings) is not worth building; if it
does, there is headroom. Uses e017 structured think + pred-H history (same as e055).

Usage: PYTHONPATH=src:. python src/experiments/e061_oracleshape/oracle_shape.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import sqlglot
from sqlglot import exp
from t2sql.genutil import ex_correct
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals
from mtsql.planning.transition import _TLS, _ops_of


def shape(sql):
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return 'flat'
    if any(a.find(x) for x in (exp.Union, exp.Intersect, exp.Except)):
        return 'set-operation'
    if len(list(a.find_all(exp.Select))) > 1:
        return 'nested subquery'
    if a.find(exp.Group):
        return 'group-by'
    if list(a.find_all(exp.AggFunc)):
        return 'aggregate'
    return 'flat'


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(e017, key=lambda k: (int(k[0]), k[1]))

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e061',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False, skeleton=False,
                          query_plan=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                          transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                          transition_derive=False, proj_conv=False)
    os.makedirs('/tmp/_e061', exist_ok=True)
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

    def run_turn(k):
        d, ti = k
        t = e017[k]; db, gold = t['db_id'], t['gold']
        inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']}
                 for j in range(ti) if j in by[d]] + [{'utterance': t['question']}]
        _TLS.target_ops = _ops_of(gold); _TLS.core_keep = 4                 # ORACLE shape filter (thread-local, safe)
        try:
            msgs = pm.build(db, inter)
            resp = llm.chat(msgs, max_tokens=4000)
            sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            sql = snap(sql, db)
        except Exception:
            sql = ''
        finally:
            _TLS.target_ops = None; _TLS.core_keep = 0
        return k, bool(ex_correct(sql, gold, db)), bool(ex_correct(t['pred_sql'], gold, db))

    orc_ok = e017_ok = n = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for k, ook, eok in ex.map(run_turn, keys):
            n += 1; orc_ok += ook; e017_ok += eok
            if n % 150 == 0:
                print(f'  {n}/{len(keys)}: oracle-shape {100*orc_ok/n:.1f} vs e017 {100*e017_ok/n:.1f}', flush=True)
    print(f'\n=== {n} turns ===')
    print(f'  FAIR-HYBRID(core4+cover) retrieval : {100*orc_ok/n:.2f}')
    print(f'  e017 baseline          : {100*e017_ok/n:.2f}')
    print(f'  vs e055 token-overlap 66.33 : {100*orc_ok/n - 66.33:+.2f}')


if __name__ == '__main__':
    main()
