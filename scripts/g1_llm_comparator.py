#!/usr/bin/env python3
"""G1 step 2: LLM COMPARATOR on the dual-model disagreement region (69 turns, ~69 cheap calls).

Rationale: open-ended error DETECTION is dead (16% wall), deterministic arbitration is dead (35%),
but CHOICE between two named alternatives WITH execution results is a repair-family task (the one
place LLMs performed: fix-rate 66.7% given exec context). Test: given question + dialogue history +
schema + candidate A/B (order randomized, seed 42) each with its execution result, pick A or B.

GATE: beat always-qwen 51% on the 69 fired turns; pair-oracle caps at 67%.

Usage:
    DEEPSEEK_API_KEY=sk-... python scripts/g1_llm_comparator.py [--judge deepseek-v4-pro] [--n 69]
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, schema as schema_mod, llm

TRELLIS = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
           'pipeline_greedy_n150/trellis.json')
OUT = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
       'pipeline_greedy_n150/g1_comparator_results.json')


def deno(ex):
    if ex.status != 'ok':
        return None
    o = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)


def exec_block(sql, db):
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return f'EXECUTION: ERROR ({ex.error[:120] if ex.error else "failed"})'
    rows = [' | '.join(str(v) for v in r) for r in list(ex.rows)[:5]]
    body = '\n'.join(rows) if rows else '(no rows)'
    return (f'EXECUTION: ok, {ex.n_rows} row(s), columns = {", ".join(ex.columns)}\n'
            f'first rows:\n{body}')


def schema_block(db, sch):
    lines = []
    for t, cols in sch.get('by_tab', {}).items():
        lines.append(f'{t}({", ".join(sorted(cols))})')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', default='deepseek-v4-pro')
    ap.add_argument('--base_url', default='https://api.deepseek.com')
    ap.add_argument('--n', type=int, default=0, help='limit fired turns (0=all)')
    a = ap.parse_args()
    key = os.environ.get('DEEPSEEK_API_KEY') or os.environ.get('OPENAI_API_KEY')
    if not key:
        sys.exit('set DEEPSEEK_API_KEY')

    tr = json.load(open(TRELLIS, encoding='utf-8'))
    SCH = schema_mod.load()
    rng = random.Random(42)
    fired = []
    for did, dlg in tr.items():
        db = dlg['db_id']
        hist = []
        for turn in dlg['turns']:
            cands = [dict(x, db_id=db) for x in turn['candidates']]
            g, qw = cands[0], next((x for x in cands if x['source'] == 'qwen3.7-max'), None)
            if qw is not None and deno(executor.run(g['sql'], db)) != deno(executor.run(qw['sql'], db)):
                fired.append({'db': db, 'q': turn['utterance'], 'ds': g, 'qw': qw,
                              'hist': list(hist)})
            sel = cands[turn.get('selected_idx', 0)]
            hist.append((turn['utterance'], sel['sql']))
    if a.n:
        fired = fired[:a.n]
    print(f'fired turns: {len(fired)}  judge={a.judge}')

    # build all prompts locally first, then fire the judge calls in PARALLEL (IO-bound)
    jobs = []
    for f in fired:
        ds_first = rng.random() < 0.5
        A, B = (f['ds'], f['qw']) if ds_first else (f['qw'], f['ds'])
        hist_txt = '\n'.join(f'Q: {q}\nSQL: {s}' for q, s in f['hist'][-2:]) or '(first turn)'
        prompt = [{'role': 'user', 'content': f'''You are comparing two SQL candidates for a multi-turn text-to-SQL task. Exactly ONE is preferred.

Database schema:
{schema_block(f['db'], SCH.get(f['db'], {}))}

Dialogue so far:
{hist_txt}

Current question: {f['q']}

Candidate A:
{A['sql']}
{exec_block(A['sql'], f['db'])}

Candidate B:
{B['sql']}
{exec_block(B['sql'], f['db'])}

Which candidate answers the current question correctly, considering the dialogue context, the schema, and the execution results? Reply with exactly one letter: A or B.'''}]
        jobs.append((f, ds_first, A, B, prompt))

    from concurrent.futures import ThreadPoolExecutor
    def call(job):
        _f, _dsf, _A, _B, _p = job
        try:
            return llm.sample(_p, a.judge, key, a.base_url, n=1, temperature=0.0, max_tokens=800)[0]
        except Exception as e:
            print(f'  call failed: {str(e)[:80]}')
            return ''
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(call, jobs))

    results = []
    ok = pos_a = picked_ds = 0
    for (f, ds_first, A, B, _), r in zip(jobs, replies):
        m = re.search(r'\b([AB])\b', (r or '').strip()[::-1])   # last standalone A/B in the reply
        letter = m.group(1) if m else ('A' if 'A' in (r or '') else 'B')
        pick = A if letter == 'A' else B
        ok += bool(pick['correct'])
        pos_a += (letter == 'A')
        picked_ds += (pick is f['ds'])
        results.append({'db': f['db'], 'q': f['q'], 'ds_first': ds_first, 'letter': letter,
                        'picked': 'ds' if pick is f['ds'] else 'qwen',
                        'picked_correct': bool(pick['correct']),
                        'ds_correct': bool(f['ds']['correct']), 'qw_correct': bool(f['qw']['correct'])})

    n = len(fired)
    print(f'\nLLM comparator ({a.judge}): {ok}/{n} ({100*ok/n:.0f}%)   '
          f'[baselines: always-qwen 51%, det-arbiter 35%, pair-oracle 67%]')
    print(f'  picked A {pos_a}/{n} (position-bias check)   picked ds {picked_ds}/{n}')
    json.dump(results, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'saved -> {OUT}')


if __name__ == '__main__':
    main()
