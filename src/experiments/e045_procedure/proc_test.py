#!/usr/bin/env python3
"""e045 PROCEDURE-GUIDED single-pass (user's 'reasonable structure guidance' = recipe + ingredients).
NOT decoupling, NOT a projection rule. Three moves the free-think e017 lacks:
  (1) DENOISE history   -> prior turns as Q + ONE-LINE SQL (drop the 1344-tok <think> noise);
  (2) INJECT MATERIALS  -> VALUE EVIDENCE: probe the DB for every literal in the question and tell the
                           model its EXACT table.column + exact casing (the 'prepare ingredients' step);
  (3) GUIDE the think   -> a fixed multi-turn text2sql PROCEDURE (referent->scope->ground->join->sql).
Targets the 26% wrong-WHERE (value/column mis-grounding) genuine-linking bucket. Single generation.
Compared to e017 one-pass (65.09) on the SAME 300-turn subset, e017 pred-H history (isolates the
current-turn effect from cascade).

Usage: PYTHONPATH=src:. python src/experiments/e045_procedure/proc_test.py [--n 300] [--ablate none|noevid|nodenoise]
"""
import argparse
import json
import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals
from mtsql.state import sql_state as S

PROCEDURE_SYS = """You are a multi-turn Text-to-SQL reasoner. You are given: the database schema, a
DENOISED dialogue history (each prior turn = its question + the ONE-LINE SQL that answered it),
VALUE EVIDENCE (for each value mentioned in the current question, the EXACT table.column that
contains it and its exact casing), and the CURRENT question.

Reason through this PROCEDURE in order inside <think>, then output the SQL:
STEP 1 REFERENT: if the current question uses a pronoun/ellipsis (these/those/it/that/them/the ones/
  there), name exactly which entity or result set from the previous turn it refers to.
STEP 2 SCOPE: classify the current question relative to the previous turn: NEW (independent),
  REFINE (add/change a filter on the same result set), PROJECT (a different attribute of the same
  entities), AGGREGATE (count/avg/max/... over the previous set), SORT, or SET (union/intersect/except).
STEP 3 GROUND: for EVERY value/condition in the question, bind it to the EXACT table.column and exact
  casing FROM THE VALUE EVIDENCE — never invent a column when the evidence names one. For every
  attribute to return, name its exact column. Whole-entity question -> SELECT *; a REFINE of a
  SELECT * query keeps SELECT *; "how many" -> a single COUNT.
STEP 4 JOIN: list the tables needed and the exact foreign-key join path linking them.
STEP 5 SQL: assemble the final SQLite query.

Output the final query on ONE line, prefixed by `SQL: `."""

_IDX = {}
CAP_RE = re.compile(r"'([^']+)'|\"([^\"]+)\"|\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\b|\b([A-Z]{2,}\d*)\b")
STOP = {'What', 'Which', 'Who', 'Where', 'When', 'How', 'Show', 'List', 'Find', 'Give', 'Return',
        'Also', 'And', 'The', 'For', 'Of', 'In', 'On', 'To', 'A', 'An', 'All', 'Please', 'Count',
        'Name', 'Names', 'I', 'Is', 'Are', 'Do', 'Does'}


def value_col_index(db_path, cap=3000):
    """{lower_value: (exact_value, [table.col, ...])} over text columns."""
    if db_path in _IDX:
        return _IDX[db_path]
    out = {}
    if not os.path.exists(db_path):
        _IDX[db_path] = out
        return out
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        cur = conn.cursor()
        tabs = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tab in tabs:
            try:
                cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{tab}")').fetchall()]
            except Exception:
                continue
            for col in cols:
                try:
                    rows = cur.execute(f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT {cap}').fetchall()
                except Exception:
                    continue
                for (v,) in rows:
                    if isinstance(v, str) and v.strip() and not v.strip().isdigit() and len(v.strip()) <= 60:
                        key = v.strip().lower()               # strip: 'Aberdeen ' -> key 'aberdeen'
                        e = out.setdefault(key, [v.strip(), []])
                        loc = f'{tab}.{col}'
                        if loc not in e[1]:
                            e[1].append(loc)
        conn.close()
    except Exception:
        pass
    _IDX[db_path] = out
    return out


def value_evidence(q, db_path):
    idx = value_col_index(db_path)
    if not idx:
        return ''
    # gather candidate spans: quoted strings + capitalized/all-caps phrases, then all contiguous
    # word n-grams of each phrase (only EXACT DB-value matches survive -> auto-filters false positives).
    phrases = []
    for m in CAP_RE.finditer(q):
        for x in (m.group(1), m.group(2), m.group(3), m.group(4)):
            if x:
                phrases.append(x.strip())
    ngrams = set()
    for p in phrases:
        w = p.split()
        for i in range(len(w)):
            for j in range(i + 1, len(w) + 1):
                span = ' '.join(w[i:j])
                if span not in STOP and (j - i > 1 or w[i] not in STOP):
                    ngrams.add(span)
    hits = []
    for span in ngrams:
        e = idx.get(span.lower())
        if e:
            hits.append((span, e))
    # drop a hit whose span is a substring of a longer hit (keep the most specific)
    hits.sort(key=lambda h: len(h[0]), reverse=True)
    kept, covered = [], []
    for span, e in hits:
        low = span.lower()
        if any(low in k and low != k for k in covered):
            continue
        covered.append(low)
        kept.append((span, e))
    lines = [f"  '{s}' -> exact value '{e[0]}' in {', '.join(e[1][:4])}" for s, e in kept]
    return ('VALUE EVIDENCE (bind each to its exact column/casing):\n' + '\n'.join(lines)) if lines else ''


def clean_state(sql):
    """denoised one-line summary of a prior SQL: just the SQL, no think."""
    return ' '.join((sql or '').split())


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--ablate', default='none', choices=['none', 'noevid', 'nodenoise', 'evidonly'])
    a = ap.parse_args()
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    keys = sorted(e017, key=lambda k: (int(k[0]), k[1]))
    import random
    random.seed(7)
    keys = random.sample(keys, min(a.n, len(keys)))

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e045',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e045', exist_ok=True)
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
        t = e017[k]; db, gold = t['db_id'], t['gold']
        db_src = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        if a.ablate == 'evidonly':
            # MINIMAL mechanism: e017's EXACT native prompt (free think, full history) + ONLY inject
            # the VALUE EVIDENCE block into the final user message. Isolates the 'ingredient'.
            inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']}
                     for j in range(ti) if j in by[d]] + [{'utterance': t['question']}]
            msgs = pm.build(db, inter)
            evid = value_evidence(t['question'], db_src)
            if evid:
                msgs[-1]['content'] += f"\n\n{evid}"
            try:
                resp = llm.chat(msgs, max_tokens=4000)
                sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
                sql = snap(sql, db)
            except Exception:
                sql = ''
            return k, bool(ex_correct(sql, gold, db)), bool(ex_correct(t['pred_sql'], gold, db)), sql
        if db not in schema_of:
            schema_of[db] = pm._pm.get_db_prompt(pm._args, db)
        # DENOISED history: prior Q + one-line SQL (no think)
        hist = []
        for j in range(ti):
            if j in by[d]:
                pj = by[d][j]
                if a.ablate == 'nodenoise':
                    hist.append(f"Turn {j}: {pj['question']}\n{pj['response']}")  # full think back
                else:
                    hist.append(f"Turn {j}: Q: {pj['question']}\n  SQL: {clean_state(pj['pred_sql'])}")
        hist_block = ('DIALOGUE HISTORY (denoised):\n' + '\n'.join(hist)) if hist else 'DIALOGUE HISTORY: (none, first turn)'
        # VALUE EVIDENCE
        evid = '' if a.ablate == 'noevid' else value_evidence(t['question'], db_src)
        user = (f"Database schema:\n{schema_of[db]}\n\n{hist_block}\n\n"
                + (evid + '\n\n' if evid else '')
                + f"CURRENT question: {t['question']}\n\nFollow the PROCEDURE, then output `SQL: `.")
        msgs = [{'role': 'system', 'content': PROCEDURE_SYS}, {'role': 'user', 'content': user}]
        try:
            resp = llm.chat(msgs, max_tokens=4000)
            sql = structured_postprocess(resp if 'SQL:' in resp else 'SQL: ' + resp,
                                         os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            sql = snap(sql, db)
        except Exception:
            sql = ''
        return k, bool(ex_correct(sql, gold, db)), bool(ex_correct(t['pred_sql'], gold, db)), sql

    proc_ok = e017_ok = n = 0
    outs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, pok, eok, sql in ex.map(run_turn, keys):
            n += 1; proc_ok += pok; e017_ok += eok
            outs.append({'k': k, 'proc_ok': pok, 'e017_ok': eok, 'sql': sql})
            if n % 50 == 0:
                print(f'  {n}/{len(keys)}: procedure {100*proc_ok/n:.1f} vs e017 {100*e017_ok/n:.1f}', flush=True)
    print(f'\n=== {n} turns (pred-H context, ablate={a.ablate}) ===')
    print(f'  PROCEDURE-guided : {100*proc_ok/n:.2f}')
    print(f'  e017 one-pass    : {100*e017_ok/n:.2f}   (Δ procedure {100*(proc_ok-e017_ok)/n:+.2f})')
    only_proc = sum(1 for o in outs if o['proc_ok'] and not o['e017_ok'])
    only_e017 = sum(1 for o in outs if o['e017_ok'] and not o['proc_ok'])
    print(f'  procedure-only-right {only_proc}  |  e017-only-right {only_e017}  (net {only_proc-only_e017:+d})')
    json.dump(outs, open('/tmp/_e045/outs.json', 'w'))


if __name__ == '__main__':
    main()
