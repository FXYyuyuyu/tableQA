"""Apply e421 only when both SQLs give the same observed answer bag."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e421_exclusion_history'))
from submit import submit as propose


def observed(connection, sql):
    deadline = time.monotonic() + 5
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
    cursor = connection.execute(sql)
    records = cursor.fetchmany(20001)
    if cursor.description is None or len(records) > 20000:
        return None
    bag = Counter(tuple((type(v), v) for v in row) for row in records)
    return len(cursor.description), bag


def submit(question, sql, database, previous=None):
    proposal, signature = propose(question, sql, previous)
    if signature is None:
        return sql, None, 'ineligible'
    try:
        with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro', uri=True)) as con:
            con.execute('BEGIN')
            first, second = observed(con, sql), observed(con, proposal)
    except sqlite3.Error:
        return sql, None, 'unavailable'
    if first is None or second is None:
        return sql, None, 'unavailable'
    if first != second:
        return sql, None, 'different'
    return proposal, signature, 'empty' if not first[1] else 'equal'


def stream(records, data_root):
    """Ordered turn records with dataset, did, tid, db, q and the seven-chain SQL."""
    states = {}
    data_root = Path(data_root).resolve()
    for row in records:
        key = row['dataset'], row['db'], row['did']
        expected, previous = states.get(key, (0, None))
        if row['tid'] != expected:
            raise ValueError(f'Expected turn {expected} for {key}')
        database = data_root / row['dataset'] / 'database' / row['db'] / (row['db'] + '.sqlite')
        sql, signature, reason = submit(row['q'], row['sql'], database, previous)
        states[key] = expected + 1, signature
        yield dict(dataset=row['dataset'], did=row['did'], tid=expected, db=row['db'], sql=sql, reason=reason)


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    for result in stream(map(json.loads, sys.stdin), args.data_root):
        print(json.dumps(result, ensure_ascii=False))
