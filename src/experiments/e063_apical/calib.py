#!/usr/bin/env python3
"""e063: calibrate DashScope-API Qwen3-8B vs LOCAL vLLM Qwen3-8B, to establish the API-vs-local error
band. Re-runs e017's structured-think config on a subset via the API and compares to the local e017
prediction on the SAME turns (same prompt build, same postprocess, same scorer).

Usage: DASHSCOPE_API_KEY=... PYTHONPATH=src:. python src/experiments/e063_apical/calib.py [--n 200]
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
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(e017, key=lambda k: (int(k[0]), k[1]))[:a.n]

    cfg = SimpleNamespace(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x',
                          run_dir='/tmp/_e063', prompt_mode='structured', history_mode='response',
                          structured_demos=True, component_edit=False, rolestate=False, skeleton=False,
                          query_plan=False, multiplicity_rule=False, schema_mode='ddl', transition_k=0,
                          transition_iso=False, transition_reasoning=False, transition_embed=False,
                          transition_hybrid=False, transition_derive=False, transition_skeleton=False,
                          proj_conv=False)
    os.makedirs('/tmp/_e063', exist_ok=True)
    pm = StructuredPrompter(cfg)
    llm = DashScopeClient(model='qwen3-8b', think=True)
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
        try:
            msgs = pm.build(db, inter)
            resp = llm.chat(msgs, max_tokens=4000, think=True)
            sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            sql = snap(sql, db)
        except Exception as e:
            sql = ''
        api_ok = bool(ex_correct(sql, gold, db))
        local_ok = bool(ex_correct(t['pred_sql'], gold, db))
        agree = (sql.strip().lower() == (t['pred_sql'] or '').strip().lower())
        return k, api_ok, local_ok, agree

    api = loc = n = agree = both = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, aok, lok, ag in ex.map(run_turn, keys):
            n += 1; api += aok; loc += lok; agree += ag; both += (aok == lok)
            if n % 50 == 0:
                print(f'  {n}/{len(keys)}: API {100*api/n:.1f} vs LOCAL {100*loc/n:.1f}', flush=True)
    print(f'\n=== {n} turns (e017 structured-think) ===')
    print(f'  API   (DashScope qwen3-8b): {100*api/n:.2f}')
    print(f'  LOCAL (vLLM Qwen3-8B)     : {100*loc/n:.2f}   (gap {100*(api-loc)/n:+.2f})')
    print(f'  exact-SQL agreement: {100*agree/n:.1f}%   |   same-correctness: {100*both/n:.1f}%')


if __name__ == '__main__':
    main()
