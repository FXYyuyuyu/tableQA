#!/usr/bin/env python3
"""e046 EXECUTION-FEEDBACK SELF-REPAIR (user: better exploit the 8B's under-used reasoning; fold a
research strategy = Self-Debug/MAC-SQL reflection into the existing candidates). GATED on empty/error
(the high-precision 'clearly wrong' signal, sized 2.99pp ceiling) -> pure upside: only touches turns
that are ALREADY wrong (empty result or execution error), so it cannot break a correct turn. For each
fired turn: replay e017's exact prompt, append the executed result as feedback, and let the model
REASON about the failure and produce a corrected SQL. Non-fired turns keep e017's prediction.

Compared to e017 (65.09) on FULL dev.

Usage: PYTHONPATH=src:. python src/experiments/e046_execfix/execfix_test.py [--n 1203] [--evid]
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
sys.path.insert(0, os.path.join(os.getcwd(), 'src', 'experiments', 'e045_procedure'))
from proc_test import value_evidence


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(t['dialog_id'], t['turn_id'])] = t
    return d


def exec_cat(sql, db):
    r = executor.run(sql or '', db)
    if r.status != 'ok':
        return 'error', (r.error or 'execution error')[:200]
    return ('empty' if r.n_rows == 0 else 'nonempty'), (f'{r.n_rows} rows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1203)
    ap.add_argument('--evid', action='store_true', help='also inject value evidence in the repair pass')
    a = ap.parse_args()
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(e017, key=lambda k: (int(k[0]), k[1]))[:a.n]

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e046',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e046', exist_ok=True)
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
        cat, info = exec_cat(t['pred_sql'], db)
        if cat == 'nonempty':                       # not fired -> keep e017 (untouched)
            return k, bool(ex_correct(t['pred_sql'], gold, db)), False, t['pred_sql']
        # FIRED: execution-feedback self-repair
        inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']}
                 for j in range(ti) if j in by[d]] + [{'utterance': t['question']}]
        msgs = pm.build(db, inter)
        why = ("returned an ERROR (" + info + "). A likely cause: a wrong/nonexistent column name, a "
               "bad join, or a syntax issue." if cat == 'error' else
               "returned 0 ROWS. An empty result on this question usually means a filter value doesn't "
               "match the DB (wrong casing/spelling — check exact stored values), an over-restrictive "
               "or wrong-column filter, or a wrong join path.")
        fb = (f"Your previous query was:\n{ ' '.join((t['pred_sql'] or '').split()) }\n\n"
              f"Executing it {why}\nRe-examine the schema, the question, and the dialogue history, "
              f"then output a CORRECTED query on one line starting with `SQL: `.")
        if a.evid:
            ev = value_evidence(t['question'], os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
            if ev:
                fb += "\n\n" + ev
        msgs = msgs + [{'role': 'user', 'content': fb}]
        try:
            resp = llm.chat(msgs, max_tokens=4000)
            new = structured_postprocess(resp if 'SQL:' in resp else 'SQL: ' + resp,
                                         os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            new = snap(new, db)
        except Exception:
            new = t['pred_sql']
        # keep repair only if it now executes non-empty/no-error (else the repair didn't help; keep it anyway
        # since original was empty/error too — pure upside)
        return k, bool(ex_correct(new, gold, db)), True, new

    ok = e017_ok = n = fired = fixed = 0
    outs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, newok, fr, sql in ex.map(run_turn, keys):
            n += 1
            e0 = bool(ex_correct(e017[k]['pred_sql'], e017[k]['gold'], e017[k]['db_id']))
            e017_ok += e0; ok += newok; fired += fr
            if fr and newok and not e0:
                fixed += 1
            outs.append({'k': k, 'newok': newok, 'e0': e0, 'fired': fr, 'sql': sql})
            if n % 200 == 0:
                print(f'  {n}/{len(keys)}: execfix {100*ok/n:.2f} vs e017 {100*e017_ok/n:.2f} (fired {fired}, fixed {fixed})', flush=True)
    print(f'\n=== {n} turns  (evid={a.evid}) ===')
    print(f'  e017            : {100*e017_ok/n:.2f}')
    print(f'  +execfix(gated) : {100*ok/n:.2f}   (Δ {100*(ok-e017_ok)/n:+.2f})')
    print(f'  fired {fired} (empty/error)  fixed {fixed}  = +{100*fixed/n:.2f}pp')
    json.dump(outs, open('/tmp/_e046/outs.json', 'w'))


if __name__ == '__main__':
    main()
