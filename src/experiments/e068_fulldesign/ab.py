#!/usr/bin/env python3
"""e068: USER'S FULL RETRIEVAL DESIGN, end-to-end on a MIXED turn distribution.

  turn 0  : retrieve by OPERATION only, from train FIRST turns (self-contained Q -> SQL)
  turn >0 : channel-1 operation/question-similar transition demos  +  channel-2 SAME-TRANSITION demos
            (prev-op -> cur-op matched, rendered as prev_q/prev_sql -> cur_q/cur_sql)

Both halves were previously measured in isolation (first-turn pool -1.00 n.s. on turn-0; two-channel
+0.40 n.s. on multi-turn). This runs the COMBINED system against the current baseline on a mixed
sample spanning all turn indices, so the design gets one clean end-to-end verdict.

Usage: DASHSCOPE_API_KEY=... PYTHONPATH=src:. python src/experiments/e068_fulldesign/ab.py [--n 300]
"""
import argparse
import json
import os
import random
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
from mtsql.planning.transition import TransitionIndex, classify_op, _toks


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    allk = sorted(e017, key=lambda k: (int(k[0]), k[1]))
    random.seed(11); keys = random.sample(allk, min(a.n, len(allk)))   # MIXED turn distribution

    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir='/tmp/_e068',
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_prevq=False, proj_conv=False)
    os.makedirs('/tmp/_e068', exist_ok=True)
    pmA = StructuredPrompter(SimpleNamespace(transition_turnaware=False, **base))   # current baseline
    pmB = StructuredPrompter(SimpleNamespace(transition_turnaware=True, **base))    # turn-0: first-turn pool
    llm = DashScopeClient(model='qwen3-8b', think=True)
    idx = TransitionIndex('sparc')
    for op, items in idx.buckets.items():
        for e in items:
            e.setdefault('_prevop', classify_op(e['prev_q']))
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try:
            return snap_literals(sql, _vm[db]) or sql
        except Exception:
            return sql

    def ch2(cur_q, prev_q, k=3):
        cop, pop = classify_op(cur_q), classify_op(prev_q)
        pool = [e for e in idx.buckets.get(cop, []) if e.get('_prevop') == pop]
        if not pool:
            return ''
        qt = _toks(cur_q) | _toks(prev_q)
        pool = sorted(pool, key=lambda e: -len(qt & (_toks(e['cur_q']) | _toks(e['prev_q']))))[:k]
        out = [f'Same-transition examples ({pop}->{cop}: how this kind of follow-up transforms the query):']
        for i, e in enumerate(pool, 1):
            out.append(f'Example {i}:\n  Prev Q: {e["prev_q"]}\n  Prev SQL: {e["prev_sql"]}\n'
                       f'  Follow-up Q: {e["cur_q"]}\n  Correct SQL: {e["cur_sql"]}')
        return '\n'.join(out) + '\n'

    def run_turn(k):
        d, ti = k
        t = e017[k]; db, gold = t['db_id'], t['gold']
        inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']}
                 for j in range(ti) if j in by[d]] + [{'utterance': t['question']}]

        def gen(msgs):
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
                sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
                return snap(sql, db)
            except Exception:
                return ''
        mA = pmA.build(db, inter)
        mB = [dict(m) for m in pmB.build(db, inter)]
        if ti > 0:                                    # channel-2 only for follow-up turns
            prev_q = by[d][ti - 1]['question']
            blk = ch2(t['question'], prev_q)
            if blk:
                mB[-1]['content'] = blk + '\n' + mB[-1]['content']
        return k, ti, bool(ex_correct(gen(mA), gold, db)), bool(ex_correct(gen(mB), gold, db))

    A = B = n = wB = wA = 0
    z = {0: [0, 0, 0], 1: [0, 0, 0]}                  # [A_ok, B_ok, n] for ti==0 / ti>0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, ti, aok, bok in ex.map(run_turn, keys):
            n += 1; A += aok; B += bok; wB += (bok and not aok); wA += (aok and not bok)
            g = 0 if ti == 0 else 1
            z[g][0] += aok; z[g][1] += bok; z[g][2] += 1
            if n % 50 == 0:
                print(f'  {n}/{len(keys)}: A(baseline) {100*A/n:.1f}  B(full design) {100*B/n:.1f}', flush=True)
    chi = (wB - wA) ** 2 / max(wB + wA, 1)
    print(f'\n=== {n} MIXED turns (API) ===')
    print(f'  A current baseline      : {100*A/n:.2f}')
    print(f'  B full design (op@t0 + op+transition@t>0) : {100*B/n:.2f}   (Δ {100*(B-A)/n:+.2f})')
    print(f'  B-only {wB} / A-only {wA}  McNemar χ²={chi:.2f} ({"SIG" if chi > 3.84 else "n.s."})')
    for g, nm in [(0, 'turn0'), (1, 'turn>0')]:
        if z[g][2]:
            print(f'  {nm}: A {100*z[g][0]/z[g][2]:.1f}  B {100*z[g][1]/z[g][2]:.1f}  (n={z[g][2]})')


if __name__ == '__main__':
    main()
