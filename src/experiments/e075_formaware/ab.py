#!/usr/bin/env python3
"""e065: TURN-AWARE retrieval rendering. Design flaw found: turn-0 (no previous turn) still receives
"Previous SQL -> Follow-up question" TRANSITION demos = format mismatch; data shows retrieval HURTS
turn-0 (75.4 -> 74.6) while helping later turns (+1.4/+2.2/+6.8). Fix: turn-0 gets SINGLE-TURN demos
(Question -> Correct SQL); later turns keep transition demos. A/B on turn-0 turns only (where it differs).

Usage: DASHSCOPE_API_KEY=... PYTHONPATH=src:. python src/experiments/e065_turnaware/ab.py [--n 250]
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
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    e017 = load('e017_think_qwen')
    keys = [k for k in sorted(e017, key=lambda k: (int(k[0]), k[1])) if k[1] == 0][:a.n]
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir='/tmp/_e065',
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False, proj_conv=False)
    os.makedirs('/tmp/_e065', exist_ok=True)
    pmA = StructuredPrompter(SimpleNamespace(transition_turnaware=True, transition_firstop='', transition_formbonus=0.0, **base))
    pmB = StructuredPrompter(SimpleNamespace(transition_turnaware=True, transition_firstop='', transition_formbonus=0.15, **base))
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
        t = e017[k]; db, gold = t['db_id'], t['gold']
        inter = [{'utterance': t['question']}]

        def gen(pm):
            try:
                resp = llm.chat(pm.build(db, inter), max_tokens=4000, think=True)
                sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
                return snap(sql, db)
            except Exception as e:
                return ''
        sa, sb = gen(pmA), gen(pmB)
        return k, bool(ex_correct(sa, gold, db)), bool(ex_correct(sb, gold, db)), (not sa), (not sb)

    A = B = n = wB = wA = empA = empB = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, aok, bok, ea, eb in ex.map(run_turn, keys):
            n += 1; A += aok; B += bok; wB += (bok and not aok); wA += (aok and not bok)
            empA += ea; empB += eb
            if n % 50 == 0:
                print(f'  {n}/{len(keys)}: A(lex) {100*A/n:.1f}  B(form) {100*B/n:.1f}', flush=True)
    chi = (wB - wA) ** 2 / max(wB + wA, 1)
    print(f'\n=== {n} FIRST turns (API) ===')
    print(f'  A lexical only : {100*A/n:.2f}')
    print(f'  B + FORM bonus 0.15    : {100*B/n:.2f}   (Δ {100*(B-A)/n:+.2f})')
    print(f'  B-only {wB} / A-only {wA}  McNemar χ²={chi:.2f} ({"SIG" if chi > 3.84 else "n.s."})')
    print(f'  EMPTY/failed preds: A {empA} ({100*empA/n:.1f}%)  B {empB} ({100*empB/n:.1f}%)')
    print(f'  full-dev projection: {100*(B-A)/n*422/1203:+.2f}pp')


if __name__ == '__main__':
    main()
