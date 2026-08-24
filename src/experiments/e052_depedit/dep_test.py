#!/usr/bin/env python3
"""e052 (user idea): identify the historical turn the current turn MOST DEPENDS ON (may be earlier than
the immediate prior — dialogs are 19% non-linear), then EDIT on that turn's structured state
(INTENT/COREF/LINK/PROJECTION/SQL). Sizing showed non-linear turns are the disaster zone: e017 46.3 vs
gold-H 69.4 (23pp gap = the linear chain anchors on the wrong recent turn). Test on those 147 turns:
e017 full-history prompt + an explicit DEPENDENCY hint injecting the true parent turn's structured block.
Two variants: PRED parent state (deployable) vs GOLD parent state (ceiling). Dependency turn identified
by gold structural similarity (oracle identification — isolates the mechanism from the id problem).

Usage: PYTHONPATH=src:. python src/experiments/e052_depedit/dep_test.py
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from mtsql.state import sql_state as S
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def sig(sql):
    s = S.extract(sql)
    if not s.parsed:
        return None
    return (frozenset(str(x).lower() for x in s.tables),
            frozenset(str(p[0]).lower() for p in s.predicates),
            frozenset(str(c).lower() for c in s.sel_cols))


def sim(a, b):
    if a is None or b is None:
        return -1.0
    i = sum(len(a[k] & b[k]) for k in range(3)); u = sum(len(a[k] | b[k]) for k in range(3))
    return i / u if u else 0.0


def struct_block(trace):
    """the post-</think> INTENT/OPERATION/COREF/LINK/PROJECTION/SQL block that gets carried."""
    r = trace.get('response', '')
    m = re.search(r'</think>(.*)', r, re.S)
    blk = (m.group(1).strip() if m else r.strip())
    return blk if 'SQL:' in blk else f"SQL: {trace.get('pred_sql','')}"


def main():
    pred = load('e017_think_qwen'); gold = load('e017_goldH_eval')
    by = {}
    for (d, ti), t in pred.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(pred, key=lambda k: (int(k[0]), k[1]))
    # non-linear turns + their gold-identified dependency parent j
    nonlin = []
    for k in keys:
        d, ti = k
        if ti == 0:
            continue
        gs = sig(pred[k]['gold']); best = ti - 1; bs = -2.0
        for j in range(ti):
            sm = sim(gs, sig(by[d][j]['gold']))
            if sm > bs:
                bs = sm; best = j
        if best != ti - 1:
            nonlin.append((k, best))
    print(f'non-linear turns: {len(nonlin)}', flush=True)

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e052',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e052', exist_ok=True)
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

    def gen(k, j, use_gold):
        d, ti = k
        db = pred[k]['db_id']
        inter = [{'utterance': by[d][t2]['question'], 'query': struct_block(by[d][t2])}
                 for t2 in range(ti) if t2 in by[d]] + [{'utterance': pred[k]['question']}]
        msgs = pm.build(db, inter)                 # e017 full-history structured prompt
        parent = gold.get((d, j), by[d][j]) if use_gold else by[d][j]
        hint = (f"\n\nDEPENDENCY: the current question most directly builds on Turn {j} "
                f"(\"{by[d][j]['question']}\"), whose committed answer was:\n{struct_block(parent)}\n"
                f"Edit THAT turn's structure (its tables/filters/projection) for the current question, "
                f"not the most recent turn.")
        msgs[-1]['content'] += hint
        try:
            resp = llm.chat(msgs, max_tokens=4000)
            sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            return snap(sql, db)
        except Exception:
            return ''

    def run_turn(item):
        k, j = item
        return k, gen(k, j, False), gen(k, j, True)

    out = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        done = 0
        for k, pd, gd in ex.map(run_turn, nonlin):
            out[k] = (pd, gd); done += 1
            if done % 30 == 0:
                print(f'  {done}/{len(nonlin)}', flush=True)

    n = len(nonlin)
    e0 = sum(bool(ex_correct(pred[k]['pred_sql'], pred[k]['gold'], pred[k]['db_id'])) for k, _ in nonlin)
    pdok = sum(bool(ex_correct(out[k][0], pred[k]['gold'], pred[k]['db_id'])) for k, _ in nonlin)
    gdok = sum(bool(ex_correct(out[k][1], pred[k]['gold'], pred[k]['db_id'])) for k, _ in nonlin)
    print(f'\n=== non-linear turns ({n}) — dependency-aware editing ===')
    print(f'  e017 (linear chain)          : {100*e0/n:.1f}')
    print(f'  + dep-hint (PRED parent state): {100*pdok/n:.1f}  (deployable)  Δ {100*(pdok-e0)/n:+.1f}')
    print(f'  + dep-hint (GOLD parent state): {100*gdok/n:.1f}  (ceiling)     Δ {100*(gdok-e0)/n:+.1f}')
    print(f'  full-dev pp if realized: PRED {100*(pdok-e0)/1203:+.2f}  GOLD {100*(gdok-e0)/1203:+.2f}')
    json.dump({f'{k[0]}|{k[1]}': out[k] for k, _ in nonlin}, open('/tmp/_e052/out.json', 'w'))


if __name__ == '__main__':
    main()
