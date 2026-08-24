#!/usr/bin/env python3
"""G1 step 3: DISAGREEMENT-TRIGGERED REPAIR (write, don't choose) on the 69 fired turns.

Steps 1 (deterministic arbiter, 35%) and 2 (LLM comparator, 30% w/ self-preference+position bias)
both failed the 51% gate. Step 3 tests the one mechanism with prior POSITIVE evidence: exec context
helps REPAIR (fix-rate 40%->66.7%) even though it never helps detection/choice. Given the two
disagreeing candidates + both execution results, the model WRITES the SQL (may copy either or
produce a third). Scored with official test-suite EX vs gold.

GATE: beat always-qwen 51% on the fired turns.

Usage:
    DEEPSEEK_API_KEY=sk-... python scripts/g1_repair.py [--judge deepseek-v4-pro]
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, schema as schema_mod, llm
from t2sql.genutil import ex_correct

TRELLIS = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
           'pipeline_greedy_n150/trellis.json')
OUT = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
       'pipeline_greedy_n150/g1_repair_results.json')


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
    return (f'EXECUTION: ok, {ex.n_rows} row(s), columns = {", ".join(ex.columns)}\n'
            f'first rows:\n' + ('\n'.join(rows) if rows else '(no rows)'))


def schema_block(db, sch):
    return '\n'.join(f'{t}({", ".join(sorted(c))})' for t, c in sch.get('by_tab', {}).items())


def parse_sql(resp):
    if not resp:
        return ''
    # prefer the last LINE that starts with SELECT (the instructed format), fences stripped
    for line in reversed(resp.splitlines()):
        s = line.strip().strip('`').strip()
        if s.upper().startswith('SELECT'):
            return ' '.join(s.strip(';').split())
    i = resp.upper().rfind('SELECT')
    if i < 0:
        return ''
    sql = resp[i:]
    for stop in ['```', '\n\n']:
        j = sql.find(stop)
        if j > 0:
            sql = sql[:j]
    return ' '.join(sql.strip().strip(';').split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', default='deepseek-v4-pro')
    ap.add_argument('--base_url', default='https://api.deepseek.com')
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
                fired.append({'db': db, 'q': turn['utterance'], 'gold': turn['gold'],
                              'ds': g, 'qw': qw, 'hist': list(hist)})
            sel = cands[turn.get('selected_idx', 0)]
            hist.append((turn['utterance'], sel['sql']))
    print(f'fired turns: {len(fired)}  judge={a.judge}')

    jobs = []
    for f in fired:
        ds_first = rng.random() < 0.5
        A, B = (f['ds'], f['qw']) if ds_first else (f['qw'], f['ds'])
        hist_txt = '\n'.join(f'Q: {q}\nSQL: {s}' for q, s in f['hist'][-2:]) or '(first turn)'
        prompt = [{'role': 'user', 'content': f'''Two SQL candidates for a multi-turn text-to-SQL question disagree in their execution results. At most one can be right; possibly both are wrong.

Database schema:
{schema_block(f['db'], SCH.get(f['db'], {}))}

Dialogue so far:
{hist_txt}

Current question: {f['q']}

Candidate 1:
{A['sql']}
{exec_block(A['sql'], f['db'])}

Candidate 2:
{B['sql']}
{exec_block(B['sql'], f['db'])}

Analyze why they disagree (which tables/columns/filters differ and what each execution shows), then write the CORRECT SQL for the current question. It may be one of the candidates or a corrected version. End your reply with the final SQL alone on its last line, starting with SELECT.'''}]
        jobs.append((f, prompt))

    from concurrent.futures import ThreadPoolExecutor
    def call(job):
        try:
            return llm.sample(job[1], a.judge, key, a.base_url, n=1, temperature=0.0, max_tokens=3000)[0]
        except Exception as e:
            print(f'  call failed: {str(e)[:80]}')
            return ''
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(call, jobs))

    results = []
    ok = copied_ds = copied_qw = third = 0
    for (f, _), r in zip(jobs, replies):
        sql = parse_sql(r)
        corr = ex_correct(sql, f['gold'], f['db'])
        ok += corr
        norm = ' '.join(sql.lower().split())
        if norm == ' '.join(f['ds']['sql'].lower().split()): copied_ds += 1
        elif norm == ' '.join(f['qw']['sql'].lower().split()): copied_qw += 1
        else: third += 1
        results.append({'db': f['db'], 'q': f['q'], 'repaired_sql': sql, 'correct': bool(corr),
                        'ds_correct': bool(f['ds']['correct']), 'qw_correct': bool(f['qw']['correct'])})

    n = len(fired)
    print(f'\nREPAIR ({a.judge}): {ok}/{n} ({100*ok/n:.0f}%)   '
          f'[gates: always-qwen 51% | pair-oracle 67% | pool-oracle 77%]')
    print(f'  output = ds-copy {copied_ds} | qwen-copy {copied_qw} | third/rewritten {third}')
    both_wrong = [x for x in results if not x['ds_correct'] and not x['qw_correct']]
    bw_fixed = sum(1 for x in both_wrong if x['correct'])
    print(f'  pair-unwinnable (both wrong) turns: {len(both_wrong)}, repair fixed {bw_fixed} of them')
    json.dump(results, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'saved -> {OUT}')


if __name__ == '__main__':
    main()
