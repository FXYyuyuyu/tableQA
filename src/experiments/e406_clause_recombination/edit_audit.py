"""Retrospective opportunity audit. Compare normalized surface ASTs; do not use for inference."""
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'e404_blind_followup'))
from trial import DATASETS, dialogues, load


@lru_cache(None)
def parts(sql):
    try:
        node = sqlglot.parse_one(sql,read='sqlite')
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(node,exp.Select):
        return None
    blocks = {}
    names = dict(expressions='projection', distinct='projection', from_='source', joins='source',
                 group='group/having', having='group/having', order='order/limit', limit='order/limit',
                 offset='order/limit', where='filter')
    for key,val in node.args.items():
        if val is None or val is False or val == []:
            continue
        block = names.get(key,'other')
        values = val if isinstance(val,list) else [val]
        blocks.setdefault(block,{})[key] = [v.sql(dialect='sqlite',normalize=True) if isinstance(v,exp.Expression)
                                             else str(v) for v in values]
    return blocks


def one_edit(sql, ref):
    candidate = parts(sql)
    if candidate is None or ref is None:
        return None
    diff = [key for key in set(ref)|set(candidate) if ref.get(key) != candidate.get(key)]
    return diff[0] if len(diff) == 1 else None


def main():
    cache, em = load()
    report = {}
    for ds in DATASETS:
        gold = {(t['did'],t['tid']):t['gold'] for t in json.loads(
            (OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json').read_text())}
        totals, blocks = Counter(),Counter()
        local_databases = set()
        for rows in dialogues(ds,cache,em):
            for i,r in enumerate(rows):
                if any(s['ts'] for s in r['lab']):
                    continue
                totals['uncovered'] += 1
                ref = parts(gold[r['did'],i])
                matches = {one_edit(s,ref) for s in r['sql']} - {None}
                totals['single_block_present'] += bool(matches)
                totals['single_block_followup'] += bool(i and matches)
                if matches:
                    local_databases.add(r['db'])
                    totals['single_block_other_submissions_correct'] += all(
                        t['lab'][t['k']]['ts'] for t in rows if t is not r)
                blocks.update(matches)
                if i:
                    totals['uncovered_followups'] += 1
                    prev = rows[i-1]
                    k = prev['k']
                    if prev['lab'][k]['ts']:
                        totals['previous_submission_correct'] += 1
                        if one_edit(prev['sql'][k],ref):
                            totals['previous_correct_single_block'] += 1
                    if all(any(x['ts'] for x in t['lab']) for t in rows if t is not r):
                        totals['sole_uncovered_followup'] += 1
        report[ds] = dict(counts=totals, distinct_local_databases=len(local_databases), overlapping_blocks=blocks)
    (OUT/'edit_audit.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == '__main__':
    main()
