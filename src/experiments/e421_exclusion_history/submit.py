"""Read ordered JSONL records (did, tid, db, q, sql) and emit final 8B submissions."""
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'e418_exclusion'))
from exclusion_sql import parse_exclusion, has_value_filter, difference_sql

NEGATION = re.compile(r"\b(?:no|not|without|except|excluding|exclude|excluded|neither|never|remove|other than)\b|n['’]t\b", re.I)


def submit(question, prediction, previous=None):
    parsed = parse_exclusion(prediction)
    if not parsed or not has_value_filter(parsed[3]):
        return prediction, None
    signature = parsed[2].this.args['query'].sql(dialect='sqlite', normalize=True)
    if not NEGATION.search(question) and signature != previous:
        return prediction, None
    return difference_sql(parsed), signature


def dialogue(records):
    state = {}
    for row in records:
        key = row.get('dataset'), row['db'], row['did']
        expected, previous = state.get(key, (0, None))
        if row['tid'] != expected:
            raise ValueError(f'Unexpected turn number for {key}, expected {expected}')
        sql, signature = submit(row['q'], row['sql'], previous)
        state[key] = expected + 1, signature
        yield dict(did=row['did'], tid=expected, db=row['db'], sql=sql, changed=signature is not None)


if __name__ == '__main__':
    for output in dialogue(map(json.loads, sys.stdin)):
        print(json.dumps(output, ensure_ascii=False))
