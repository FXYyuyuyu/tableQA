#!/usr/bin/env python3
"""Wait for the four preregistered first-turn runs, validate completeness, then score.

Writes a persistent progress/failure record; never starts dev experiments.
"""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path('/data/fxy/workspace/text2sql-multiturn-GPT')
E = REPO / 'src/experiments/e340_error_targeted'
RUNS = {f'e340{tag}_{arm}': count for arm in ('ft_both', 'ft_con2') for tag, count in (('s', 420), ('t', 600))}

def progress():
    out = {}
    for name, expected in RUNS.items():
        root = REPO / 'src/runs' / name
        path = root / 'traces.jsonl'
        rows = []
        if path.exists():
            for line in path.read_text().splitlines():
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: pass  # A writer may be appending its last line.
        unique = {(str(row['dialog_id']), row['turn_id']) for row in rows}
        valid = len(rows) == len(unique) == expected and all(row['turn_id'] == 0 and row['n_turns'] == 1 for row in rows)
        out[name] = dict(turns=len(rows), expected=expected, empty_sql=sum(not row['pred_sql'] for row in rows),
                         complete=valid and (root / 'metrics.json').exists())
    return out

def write_status(state, runs, **extra):
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    target = E / 'resources_status.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(state=state, updated_at=now, runs=runs, **extra), ensure_ascii=False, indent=2))
    temp.replace(target)

def main():
    os.chdir(REPO)
    deadline = time.monotonic() + 6 * 3600
    while True:
        runs = progress()
        write_status('generating', runs)
        if all(row['complete'] for row in runs.values()): break
        if time.monotonic() > deadline:
            write_status('failed', runs, error='Generation did not finish within six hours; no partial scores emitted.')
            return 1
        time.sleep(30)
    write_status('evaluating', runs)
    env = dict(os.environ, PYTHONPATH='src:.', R2_PREC='1', NP='8', PYTHONUNBUFFERED='1')
    try:
        with (E / 'eval_ft.log').open('w') as log:
            subprocess.run([sys.executable, str(E / 'eval_ft.py'), 'ft_both', 'ft_con2'], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        write_status('failed', runs, error=str(exc), log=str(E / 'eval_ft.log'))
        return 1
    write_status('complete', runs, log=str(E / 'eval_ft.log'), note='First-turn train screening only; no IM or dev claim.')
    return 0

if __name__ == '__main__': sys.exit(main())
