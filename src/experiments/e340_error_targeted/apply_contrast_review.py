#!/usr/bin/env python3
"""Publish only individually reviewed contrast entries; bind decisions to content hashes."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path('src/experiments/e340_error_targeted')

def digest(row):
    fields = {key: row[key] for key in ('db', 'q', 'prev_q', 'wrong', 'gold', 'quote', 'why', 'prompt_version')}
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def main():
    decisions = json.loads((ROOT / 'contrast2_review.json').read_text())['entries']
    kept, quarantine, counts = [], [], Counter()
    for row in map(json.loads, (ROOT / 'contrast2_bank.jsonl').read_text().splitlines()):
        key = '|'.join(map(str, row['key']))
        decision = decisions.get(key)
        if decision and decision['sha256'] != digest(row):
            raise RuntimeError(f'{key}: source changed after review')
        if decision and decision['decision'] == 'keep':
            kept.append(dict(row, review=dict(reviewer='assistant_semantic_review', **decision)))
            counts['kept_first_turn'] += not row['prev_q']
        else:
            quarantine.append(dict(row, review=decision or dict(decision='unreviewed')))
    if not kept: raise RuntimeError('No reviewed contrast entries')
    for filename, rows in [('contrast2_bank_reviewed.jsonl', kept), ('contrast2_quarantine.jsonl', quarantine)]:
        (ROOT / filename).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    print(dict(kept=len(kept), quarantined=len(quarantine), **counts))

if __name__ == '__main__': main()
