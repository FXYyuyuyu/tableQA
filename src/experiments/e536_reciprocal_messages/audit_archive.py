"""Measure how often direct-message routing is addressable before live generation."""
from collections import Counter
import json
from pathlib import Path
import sys

from messages import records, route

HERE=Path(__file__).resolve().parent

def audit(ds):
    path=HERE.parent/'e523_compact_roster'/f'rows_full_{ds}.json'
    counts=Counter()
    types=Counter()
    past={}
    touched=set()
    for row in json.loads(path.read_text()):
        did,q,db=(row[k] for k in ('did','q','db'))
        truth=row['arms']['P167']
        nodes=[dict(records=records(ds,db,s,q),received=[]) for s in truth['slots']]
        if row['tid']:
            old,old_q=past[did]
            routed=route(old,q,old_q,True)
            triggered=any(borrowed for _,borrowed,_ in routed)
            counts['followups']+=1
            if triggered:
                touched.add(did)
                counts['triggered_followups']+=1
                counts['triggered_followups_current_correct']+=truth['label']['ts']
                counts['triggered_followups_has_solution_but_wrong']+=not truth['label']['ts'] and any(truth['ok'])
                counts['triggered_followups_missing_solution']+=not any(truth['ok'])
                counts['receiver_slots']+=sum(bool(borrowed) for _,borrowed,_ in routed)
                for _,borrowed,_ in routed:
                    types.update(f['kind'] for f in borrowed)
        past[did]=(nodes,q)
    return dict(counts=counts,touched_dialogues=len(touched),types=types,dialogues=sorted(touched,key=int))

if __name__=='__main__':
    ds=sys.argv[1]
    result=audit(ds)
    (HERE/f'archive_gate_{ds}.json').write_text(json.dumps(result,indent=2))
    print(ds,result,flush=True)
