"""Measure attainable IM with the alternatives admitted by the fixed runtime gate."""
from collections import defaultdict
import sys
from run import BASE, HERE, read, prepare
import json

def measure(ds):
    rows=read(BASE/f'e523_compact_roster/rows_full_{ds}.json')
    grouped=defaultdict(list)
    for r in rows:
        a=r['arms']['P167']
        grouped[r['did']].append((r,a))
    flips=[]
    for did,group in grouped.items():
        best=[]; worst=[]; hit=[]
        for i,(r,a) in enumerate(group):
            opts=prepare(ds,(r,a),group[:i])
            labels=dict(zip(a['slots'],a['ok']))
            labels[a['chosen']]=a['label']['ts']
            valid=[labels[a['chosen']]] if not opts else [labels[s] for s,_,_ in opts[0]]
            best.append(any(valid))
            worst.append(all(valid))
            hit.append(bool(opts))
        original=all(a['label']['ts'] for _,a in group)
        flips.append(dict(did=did,rescuable=not original and all(best),vulnerable=original and not all(worst),
                          any_trigger=any(hit)))
    return {k:sum(r[k] for r in flips) for k in ('rescuable','vulnerable','any_trigger')}
if __name__=='__main__':
    out={ds:measure(ds) for ds in ('sparc','cosql')}
    (HERE/'oracle_opportunities.json').write_text(json.dumps(out,indent=2))
    print(out)
