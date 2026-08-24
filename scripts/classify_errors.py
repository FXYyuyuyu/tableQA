#!/usr/bin/env python3
"""
LLM-based error classification for multi-turn Text-to-SQL errors.

Input:  log/.../errors.json  (543 entries: 227 EM-only + 316 EX-fail)
Output: log/.../classified_errors.json  (all entries + error_type field)

EX-pass entries → labeled 'execution_equivalent_mismatch' automatically (no API call).
EX-fail entries → classified by DeepSeek API (~316 calls).

Usage:
    export DEEPSEEK_API_KEY=...
    export https_proxy=socks5://127.0.0.1:7897
    python scripts/classify_errors.py [--resume]
"""

import asyncio
import json
import os
import sys
import time
import argparse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.process_sql import get_schema
from eval.exec_eval import exec_on_db_
import openai

LOG_DIR = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
DB_DIR = 'data/sparc/database'  # regular db (not testsuite) for getting exec errors
ERRORS_PATH = os.path.join(LOG_DIR, 'errors.json')
OUTPUT_PATH = os.path.join(LOG_DIR, 'classified_errors.json')

VALID_TYPES = [
    'schema_linking',   # wrong table/column referenced
    'predicate',        # missing or wrong WHERE/HAVING condition
    'join',             # missing or wrong JOIN / foreign key
    'context',          # multi-turn context forgetting or wrong propagation
    'set_operation',    # missing/wrong INTERSECT/UNION/EXCEPT
    'aggregation',      # wrong GROUP BY / aggregate function
    'other',
]

CLASSIFY_PROMPT = """\
You are an expert in SQL and multi-turn dialogue systems.
Analyze the following Text-to-SQL prediction failure and classify its root cause.

=== Dialog History (previous turns) ===
{history}

=== Current Turn ===
Utterance: {utterance}
Turn index: {turn_id}  (0 = first turn in the dialog)

=== Database Schema ===
{schema}

=== SQL Comparison ===
Gold SQL:      {gold}
Predicted SQL: {pred}
Execution error (if any): {exec_error}

=== Task ===
Classify this error as EXACTLY ONE of:
  schema_linking  – wrong table or column name referenced (causes "no such table/column" errors)
  predicate       – missing or wrong WHERE/HAVING filter condition or value
  join            – missing JOIN, wrong JOIN condition, or wrong foreign key usage
  context         – multi-turn context error: forgetting constraints from previous turns,
                    or propagating wrong conditions (only applicable when turn_id >= 1)
  set_operation   – missing or wrong INTERSECT / UNION / EXCEPT / NOT IN
  aggregation     – wrong GROUP BY, aggregate function (COUNT/SUM/AVG), or HAVING clause
  other           – does not clearly fit any category above

Reply with ONLY the category name, nothing else.\
"""


def get_schema_str(db_id):
    db_path = os.path.join(DB_DIR, db_id, f'{db_id}.sqlite')
    try:
        schema = get_schema(db_path)
        return '\n'.join(f'  {tbl}: {", ".join(cols)}' for tbl, cols in schema.items())
    except Exception as e:
        return f'(schema unavailable: {e})'


def get_exec_error(pred_sql, db_id):
    db_path = os.path.join(DB_DIR, db_id, f'{db_id}.sqlite')
    try:
        status, result = asyncio.run(exec_on_db_(db_path, pred_sql))
        if status == 'exception':
            return str(result)
        return 'no execution error (result may be semantically wrong)'
    except Exception as e:
        return f'(could not execute: {e})'


def classify_with_llm(entry, schema_str, exec_error, client, model):
    history = entry.get('history', [])
    if history:
        history_str = '\n'.join(
            f'  Turn {i}: "{h["utterance"]}"  →  {h["gold"]}'
            for i, h in enumerate(history)
        )
    else:
        history_str = '  (none — this is the first turn)'

    prompt = CLASSIFY_PROMPT.format(
        history=history_str,
        utterance=entry['utterance'],
        turn_id=entry['turn_id'],
        schema=schema_str,
        gold=entry['gold'],
        pred=entry['pred'],
        exec_error=exec_error,
    )

    while True:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=20,
                temperature=0,
            )
            label = resp.choices[0].message.content.strip().lower()
            # take first word and strip punctuation
            label = label.split()[0].rstrip('.,;:') if label else 'other'
            return label if label in VALID_TYPES else 'other'
        except Exception as e:
            print(f'    API error: {e}, retrying in 10s...')
            time.sleep(10)


def print_distribution(classified):
    ex_fail = [e for e in classified if e.get('ex_fail', False)]
    if not ex_fail:
        return
    dist = Counter(e['error_type'] for e in ex_fail)
    total = len(ex_fail)
    print(f'\nError type distribution (EX fail, N={total}):')
    for etype, cnt in dist.most_common():
        bar = '█' * int(cnt / total * 30)
        print(f'  {etype:<22} {cnt:3d}  ({cnt/total*100:5.1f}%)  {bar}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--api_key', default=None, help='API key (overrides env var)')
    parser.add_argument('--base_url', default='https://api.deepseek.com')
    parser.add_argument('--model', default='deepseek-v4-pro')
    parser.add_argument('--resume', action='store_true',
                        help='skip already-classified entries in output file')
    parser.add_argument('--log_dir', default=LOG_DIR)
    args = parser.parse_args()

    errors_path = os.path.join(args.log_dir, 'errors.json')
    output_path = os.path.join(args.log_dir, 'classified_errors.json')

    api_key = (args.api_key or os.environ.get('DEEPSEEK_API_KEY')
               or os.environ.get('OPENAI_API_KEY'))
    client = openai.OpenAI(api_key=api_key, base_url=args.base_url)

    with open(errors_path, encoding='utf-8') as f:
        errors = json.load(f)
    print(f'Loaded {len(errors)} error entries  '
          f'({sum(1 for e in errors if e.get("ex_fail")) } EX-fail, '
          f'{sum(1 for e in errors if not e.get("ex_fail"))} EM-only)')

    # resume support
    done_keys = set()
    classified = []
    if args.resume and os.path.exists(output_path):
        with open(output_path, encoding='utf-8') as f:
            classified = json.load(f)
        done_keys = {(e['dialog_id'], e['turn_id']) for e in classified}
        print(f'Resuming: {len(done_keys)} already done')

    # label EM-only entries automatically (no API needed)
    for entry in errors:
        key = (entry['dialog_id'], entry['turn_id'])
        if key in done_keys:
            continue
        if not entry.get('ex_fail', False):
            classified.append({**entry, 'error_type': 'execution_equivalent_mismatch'})
            done_keys.add(key)

    # classify EX-fail entries via LLM
    to_classify = [
        e for e in errors
        if e.get('ex_fail', False) and (e['dialog_id'], e['turn_id']) not in done_keys
    ]
    print(f'EX-fail entries to classify via LLM: {len(to_classify)}')

    schema_cache = {}
    for i, entry in enumerate(to_classify):
        db_id = entry['db_id']
        print(f'[{i+1:3d}/{len(to_classify)}] '
              f'dialog {entry["dialog_id"]}-{entry["turn_id"]}  db={db_id}', end='  ')
        sys.stdout.flush()

        if db_id not in schema_cache:
            schema_cache[db_id] = get_schema_str(db_id)
        schema_str = schema_cache[db_id]
        exec_error = get_exec_error(entry['pred'], db_id)

        error_type = classify_with_llm(entry, schema_str, exec_error, client, args.model)
        print(f'→ {error_type}')

        classified.append({**entry, 'error_type': error_type, 'exec_error': exec_error})
        done_keys.add((entry['dialog_id'], entry['turn_id']))

        # save incrementally after each entry
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(classified, f, ensure_ascii=False, indent=2)

    print(f'\nDone. {len(classified)} entries saved → {output_path}')
    print_distribution(classified)


if __name__ == '__main__':
    main()
