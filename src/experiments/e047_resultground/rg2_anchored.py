#!/usr/bin/env python3
"""e047b REFINED prior-result-anchored candidate (user Q4: give the pool one genuinely-orthogonal,
multi-turn-specific path). Diagnosis of e047: result-grounding ALONE was weak (59.02) because
re-deriving from prior RESULTS loses the structure signal that prior QUESTIONS carry; NL-only
(prior questions, 64.17) keeps structure but loses factual anchors (exact values/case, the actual
entity set a pronoun refers to). REFINEMENT = COMBINE: prior QUESTIONS (cascade-immune, structure)
+ prior RESULT ENTITY LIST (denotation anchor for coref + value/case). Immediately-prior turn shows
the FULL projected entity list (the set "those/them" refers to); earlier turns compact.

Measured the only way that matters: (1) standalone vs NL-only 64.17 / e047 59.02; (2) ORACLE lift
added to the 7-pool (orthogonality); (3) DEPLOYMENT — does adding it as an 8th consensus candidate
move P4+nl7 (70.49)? Prior context = e017 pred-H results (isolates current-turn effect, causal口径).

Usage: PYTHONPATH=src:. python src/experiments/e047_resultground/rg2_anchored.py [--n 1203]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from t2sql.genutil import ex_correct
from t2sql import executor
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals

_saved = sys.argv
sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _saved

RG2_SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query,
using the database schema and the previous turns. For each previous turn you are given its QUESTION and
the ACTUAL ENTITIES its answer returned (facts) — you are NOT given any prior SQL. Two rules:
1. Re-derive the full query for the CURRENT question yourself from the schema and the previous QUESTIONS
   (they tell you what structure/filters the conversation has built up). Do NOT copy a prior query shape.
2. When the current question refers back ("these", "those", "them", "the ones", "of them", "which of
   these"), it refers to the ENTITIES listed for the most recent turn — use those exact values.
Reason inside <think>: INTENT, COREF (what any pronoun refers to, grounded in the listed entities),
whether the current turn ADDS a constraint to the previous set or asks something new, CONSTRAINTS,
PROJECTION (whole-entity -> SELECT *; "how many" -> COUNT). Then output `SQL: ` and one-line SQLite."""

CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}


def repair(sql, db):
    if db not in _FSUP:
        _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1:
        sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2:
        sql = s2
    return sql


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(t['dialog_id'], t['turn_id'])] = t
    return d


def entity_list(sql, db, full):
    """Result denotation as a clean entity list. `full`=True for the immediately-prior turn (show all,
    up to 40); else compact (first 6). Prefers the first non-numeric projected column as the entity set."""
    r = executor.run(sql or '', db)
    if r.status != 'ok':
        return '(unanswerable)'
    if r.n_rows == 0:
        return '(empty set)'
    cols = list(r.columns) if r.columns else []
    # choose entity column: first column whose values are mostly non-numeric; else col 0
    ci = 0
    for j in range(len(cols) or 1):
        vals = [row[j] for row in r.rows[:20] if j < len(row)]
        nonnum = sum(1 for v in vals if not (isinstance(v, (int, float)) or (isinstance(v, str) and v.replace('.', '', 1).lstrip('-').isdigit())))
        if vals and nonnum >= len(vals) * 0.5:
            ci = j; break
    vals = [row[ci] for row in r.rows if ci < len(row)]
    cname = cols[ci] if ci < len(cols) else 'result'
    lim = 40 if full else 6
    shown = vals[:lim]
    body = ', '.join(str(v) for v in shown)
    more = f' ... (+{len(vals) - lim} more)' if len(vals) > lim else ''
    tag = f'{cname}=[{body}{more}]'
    if len(cols) > 1:  # multi-column result: note the shape
        tag += f'  (result had {len(cols)} columns, {r.n_rows} rows)'
    return tag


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
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e047b',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e047b', exist_ok=True)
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
        t = e017[k]; db = t['db_id']
        if db not in schema_of:
            schema_of[db] = pm._pm.get_db_prompt(pm._args, db)
        hist = []
        for j in range(ti):
            if j in by[d]:
                pj = by[d][j]
                full = (j == ti - 1)   # full entity list only for the immediately-prior turn
                hist.append(f"Turn {j + 1} question: {pj['question']}\n  returned: {entity_list(pj['pred_sql'], db, full)}")
        hb = ('Previous turns:\n' + '\n'.join(hist)) if hist else 'Previous turns: (none — this is the first question)'
        user = f"Database schema:\n{schema_of[db]}\n\n{hb}\n\nCURRENT question: {t['question']}\n\nOutput `SQL: `."
        msgs = [{'role': 'system', 'content': RG2_SYSTEM}, {'role': 'user', 'content': user}]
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
    json.dump({f'{k[0]}|{k[1]}': v for k, v in outs.items()}, open('/tmp/_e047b/outs.json', 'w'))

    # standalone + oracle orthogonality + DEPLOYMENT (8th consensus candidate)
    def sig(sql, db):
        ex = executor.run(sql or '', db)
        return (tuple(sorted(ex.rows)), len(ex.columns)) if ex.status == 'ok' else None, ex

    def consensus(cands, db, extra):
        pool = list(cands) + ([extra] if extra else [])
        groups = defaultdict(list)
        for i, s in enumerate(pool):
            sg, ex = sig(s, db)
            if ex.status == 'ok' and ex.n_rows > 0:
                groups[sg].append(i)
        if groups:
            bs = max(groups, key=lambda g: (len(groups[g]), -min(groups[g])))
            return pool[min(groups[bs])]
        return pool[0]

    rg = e0 = nlk = 0
    orc7 = orc8 = 0
    dep7 = dep8 = 0                 # deployment: P4+nl7 (current best) vs +rg2 as 9th
    for k in keys:
        t = e017[k]; db, gold = t['db_id'], t['gold']
        ok = lambda s: bool(ex_correct(s, gold, db))
        rg += ok(outs[k]); e0 += ok(t['pred_sql']); nlk += ok(nl.get(k, ''))
        base_pool = [runs[c][k]['pred_sql'] for c in CONFIGS if k in runs[c]] + ([nl[k]] if k in nl else [])
        p7 = any(ok(s) for s in base_pool)
        orc7 += p7; orc8 += (p7 or ok(outs[k]))
        rcands = [repair(runs[c][k]['pred_sql'], db) for c in CONFIGS if k in runs[c]]
        pick7 = consensus(rcands, db, repair(nl[k], db) if k in nl else None)
        rcands8 = rcands + ([repair(nl[k], db)] if k in nl else [])
        pick8 = consensus(rcands8, db, repair(outs[k], db) if outs[k] else None)
        dep7 += ok(pick7); dep8 += ok(pick8)
    n = len(keys)
    print(f'\n=== {n} turns ===')
    print(f'  e017            : {100*e0/n:.2f}')
    print(f'  NL-only         : {100*nlk/n:.2f}')
    print(f'  e047b anchored  : {100*rg/n:.2f}   (vs e047 59.02)')
    print(f'  ORACLE 7-pool   : {100*orc7/n:.2f}')
    print(f'  ORACLE 7+rg2 (8): {100*orc8/n:.2f}   (orthogonal lift {100*(orc8-orc7)/n:+.2f}pp)')
    print(f'  DEPLOY P4+nl7   : {100*dep7/n:.2f}')
    print(f'  DEPLOY +rg2     : {100*dep8/n:.2f}   (Δ {100*(dep8-dep7)/n:+.2f})')
    print('E047B_DONE', flush=True)


if __name__ == '__main__':
    main()
