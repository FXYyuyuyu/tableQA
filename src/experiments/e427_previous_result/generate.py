"""Paired, closed-loop Qwen3-8B generation on question-selected training dialogues."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS / 'e420_exclusion_transfer'))
from run_panel import MIRRORS, ROOT, SETS, layout, read, schema, transcript, trial, write

REFER = re.compile(r'\b(?:those|these|them|their|ones)\b', re.I)


def digest(salt, *args):
    return hashlib.sha256(json.dumps([salt, *args]).encode()).digest()


def select(ds, salt='e427', excluded_dbs=frozenset(), require_suite=False):
    skip = set(read(EXPS / MIRRORS[ds]))
    for source in ['e420_exclusion_transfer', 'e422_observed_exclusion/new_panel']:
        skip.update(d['did'] for d in read(EXPS / source / f'panel_{ds}.json'))
    for pair in read(EXPS / 'e415_paired_scope' / f'pairs_{ds}.json'):
        skip.update(i for i, _ in pair['ends'])
    cells = defaultdict(lambda: defaultdict(list))
    for i, d in enumerate(read(ROOT / 'data' / ds / 'train.json')):
        qs = [t['utterance'] for t in d['interaction']]
        db = d['database_id']
        if i in skip or len(qs) < 2 or db in excluded_dbs:
            continue
        ref = any(REFER.search(q) for q in qs[1:])
        cells[d['database_id'], len(qs)][ref].append(dict(did=i, db=d['database_id'], qs=qs, refer=ref))
    pairs = defaultdict(list)
    for (db, n), by_ref in cells.items():
        if require_suite and len(list((EXPS / 'e278_train_testsuite/suite_train' / db).glob('*.sqlite'))) != 40:
            continue
        if False in by_ref and True in by_ref:
            pairs[db].append((n, [min(records, key=lambda d: digest(salt, ds, d['did'])) for records in by_ref.values()]))
    chosen = []
    for db in sorted(pairs, key=lambda db: digest(salt, ds, db))[:32]:
        _, pair = min(pairs[db], key=lambda p: digest(salt, ds, db, p[0]))
        chosen.extend(sorted(pair, key=lambda d: d['refer']))
    return chosen


def preview(path, sql):
    if not sql:
        return dict(status='unavailable')
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as conn:
            deadline = time.monotonic() + 2
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 5000)
            cursor = conn.execute(sql)
            names = [c[0] for c in cursor.description]
            rows = cursor.fetchmany(1001)
    except (sqlite3.Error, TypeError, UnicodeError):
        return dict(status='unavailable')
    def display(v):
        if isinstance(v, bytes):
            return '(binary value)'
        return v[:80] if isinstance(v, str) else v
    return dict(columns=names[:6], total_columns=len(names),
                row_count=len(rows) if len(rows) <= 1000 else '>1000',
                example_rows=[[display(v) for v in row[:6]] for row in rows[:3]])


def generate_dialogue(job, folder, arms, intro):
    ds, d, header = job
    did, db, qs = d['did'], d['db'], d['qs']
    previous = dict.fromkeys(arms, '')
    database = ROOT / 'data' / ds / 'database' / db / (db+'.sqlite')
    for tid, q in enumerate(qs):
        for arm in (previous if tid else ['plain']):
            user = header
            if tid:
                user += transcript(qs[:tid]) + '\nPredicted SQL for preceding question:\n' + (previous[arm] or '(unavailable)') + '\n'
                if arm != 'plain':
                    evidence = preview(database, previous[arm])
                    if arm == 'metadata':
                        evidence.pop('example_rows', None)
                    user += intro + '\n' + json.dumps(evidence, ensure_ascii=False) + '\n'
            user += f'User {tid+1}: {q}'
            name = f'{ds}-{did}-{tid}-{arm}'
            trial.generate((name, trial.PLAIN, user))
            previous[arm] = read(folder / 'answers' / (name+'.json'))['sql']
        if tid == 0:
            previous = dict.fromkeys(arms, previous['plain'])


def run(folder=OUT, arms=('plain', 'feedback'), salt='e427', excluded_dbs=frozenset(),
        require_suite=False, intro='Observed result of that prediction (up to three example rows):'):
    trial.OUT = folder
    (folder / 'answers').mkdir(exist_ok=True)
    jobs = []
    for ds in SETS:
        panel = select(ds, salt, excluded_dbs, require_suite)
        path = folder / f'panel_{ds}.json'
        if path.exists():
            assert read(path) == panel
        write(path, panel)
        fks = {s['db_id']: layout(s) for s in read(ROOT / 'data' / ds / 'tables.json')}
        for d in panel:
            db = d['db']
            header = 'SQLite schema:\n'+schema(ds, db)[0]+'\nForeign keys: '+fks[db]+'\n'
            jobs.append((ds, d, header))
        print(ds, len(panel), sum(len(d['qs']) for d in panel), flush=True)
    with ThreadPoolExecutor(28) as pool:
        list(pool.map(partial(generate_dialogue, folder=folder, arms=arms, intro=intro), jobs))
    print('complete', flush=True)


if __name__ == '__main__':
    run()
