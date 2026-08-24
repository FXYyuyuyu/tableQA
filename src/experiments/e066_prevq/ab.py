#!/usr/bin/env python3
"""e066: MINIMAL single-variable test — show the PREVIOUS QUESTION in transition demos.

Gap found by inspecting the actual rendered prompt: the retrieved demo shows
  Previous SQL -> Follow-up question -> Correct SQL
i.e. the previous SQL appears FROM NOWHERE. The model cannot see WHICH INTENT the previous SQL
encoded, so the demonstrated transition is semantically incomplete (it has the destination question
but not the origin question). e064 tested adding prev_q but CONFOUNDED it (3 extra demos + prev-op
filter + longer prompt). Here: SAME k=6, SAME ranking, ONLY the rendering adds 'Previous question'.

A = current rendering, B = + Previous question. Multi-turn turns only (ti>0), DashScope API.
Usage: DASHSCOPE_API_KEY=... PYTHONPATH=src:. python src/experiments/e066_prevq/ab.py [--n 250]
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
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    keys = [k for k in sorted(e017, key=lambda k: (int(k[0]), k[1])) if k[1] > 0][:a.n]
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir='/tmp/_e066',
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, proj_conv=False)
    os.makedirs('/tmp/_e066', exist_ok=True)
    pmA = StructuredPrompter(SimpleNamespace(transition_prevq=False, **base))
    pmB = StructuredPrompter(SimpleNamespace(transition_prevq=True, **base))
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

        def gen(pm):
            try:
                resp = llm.chat(pm.build(db, inter), max_tokens=4000, think=True)
                sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
                return snap(sql, db)
            except Exception:
                return ''
        return k, bool(ex_correct(gen(pmA), gold, db)), bool(ex_correct(gen(pmB), gold, db))

    A = B = n = wB = wA = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, aok, bok in ex.map(run_turn, keys):
            n += 1; A += aok; B += bok; wB += (bok and not aok); wA += (aok and not bok)
            if n % 50 == 0:
                print(f'  {n}/{len(keys)}: A(no prev_q) {100*A/n:.1f}  B(+prev_q) {100*B/n:.1f}', flush=True)
    chi = (wB - wA) ** 2 / max(wB + wA, 1)
    print(f'\n=== {n} multi-turn turns (API) ===')
    print(f'  A demos without Previous question : {100*A/n:.2f}')
    print(f'  B demos WITH Previous question    : {100*B/n:.2f}   (Δ {100*(B-A)/n:+.2f})')
    print(f'  B-only {wB} / A-only {wA}  McNemar χ²={chi:.2f} ({"SIG" if chi > 3.84 else "n.s."})')


if __name__ == '__main__':
    main()
