#!/usr/bin/env python3
"""Test the query-plan candidate's SOLVE RATE on the 48 structural-sweet-spot oracle-negative turns
(nest/multi-join/setop where NO current candidate got gold's shape). Zero selection interference —
just: does query-plan reasoning solve these hard nested/join queries? Uses e017 pred-H history.

Usage: PYTHONPATH=src:. python src/experiments/e043_cascade/query_plan_test.py
"""
import json
import os
import sys
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import sqlglot
from sqlglot import exp
from t2sql.genutil import ex_correct
from mtsql.state.rolestate import vector as rs_vector
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals

CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def is_sweet(gold):
    try:
        a = sqlglot.parse_one(gold.replace('"', "'"), read='sqlite')
    except Exception:
        return False
    tabs = len({t.name.lower() for t in a.find_all(exp.Table) if t.name})
    nest = len(list(a.find_all(exp.Select))) > 1
    setop = any(a.find(x) for x in (exp.Union, exp.Intersect, exp.Except))
    return nest or setop or tabs >= 2


def main():
    runs = {c: load(c) for c in CONFIGS}
    nl = {}
    for l in open('src/runs/e043_nlonly_clean/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); nl[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    e017 = runs['e017_think_qwen']
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t

    # the 48 sweet-spot turns: oracle-neg (all 7 wrong) AND no candidate got gold shape AND sweet complexity
    targets = []
    for k in sorted(e017, key=lambda k: (int(k[0]), k[1])):
        db, gold = e017[k]['db_id'], e017[k]['gold']
        cands = [runs[c][k]['pred_sql'] for c in CONFIGS if k in runs[c]] + ([nl[k]] if k in nl else [])
        if any(ex_correct(s, gold, db) for s in cands):
            continue
        grs = rs_vector(gold)
        if grs is None or any(rs_vector(s) == grs for s in cands):
            continue                                   # linking (shape available) -> skip
        if is_sweet(gold):
            targets.append(k)
    print(f'sweet-spot target turns: {len(targets)}', flush=True)

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_qppm',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          query_plan=True, component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_qppm', exist_ok=True)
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
        db, gold = e017[k]['db_id'], e017[k]['gold']
        inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']}
                 for j in range(ti) if j in by[d]] + [{'utterance': e017[k]['question']}]
        msgs = pm.build(db, inter)
        try:
            resp = llm.chat(msgs, max_tokens=4000)
            sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            sql = snap(sql, db)
        except Exception:
            sql = ''
        return k, gold, db, sql

    solved = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, gold, db, sql in ex.map(run_turn, targets):
            ok = bool(ex_correct(sql, gold, db))
            solved.append(ok)
            if ok:
                print(f'  SOLVED [{k[0]}-{k[1]}]: {sql[:80]}', flush=True)
    ns = sum(solved)
    print(f'\n=== query-plan SOLVE RATE on {len(targets)} sweet-spot turns: {ns}/{len(targets)} = '
          f'{100*ns/len(targets):.0f}% ===')
    print(f'realizable oracle gain if all picked: +{100*ns/1203:.2f}pp of QM-TS '
          f'(before consensus-selection discount)')


if __name__ == '__main__':
    main()
