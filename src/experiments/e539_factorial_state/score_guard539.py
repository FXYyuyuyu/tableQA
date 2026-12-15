"""Reuse exact labels when grounded replay returns identical candidate pools."""
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import sys

from state import route

HERE=Path(__file__).resolve().parent
os.environ['E539_GROUNDED']='1'

def read(path):
    return json.loads(path.read_text())

def run(panel,ds):
    template=read(panel/f'complete_{ds}.json')
    root=panel/'grounded'
    rows=read(panel/f'rows_complete_{ds}.json')
    ids=read(panel/f'plan_{ds}.json')
    arms=('independent','fact','structured')
    trace={did:{a:read(root/'rollouts'/ds/a/f'{did}.json') for a in arms} for did in ids}
    grouped=defaultdict(list)
    receivers=defaultdict(Counter)
    diagnostic=Counter()
    scores={a:dict(template['scores']['independent']) for a in arms}
    for a in arms:
        for detail in ('prompt_tokens','completion_tokens'):
            scores[a][detail]=sum(node['usage'][detail] for d in trace.values() for s in d[a] for node in s)
    for row in rows:
        did,tid=row['did'],row['tid']
        for a in arms:
            now=trace[did][a][tid]
            base=trace[did]['independent'][tid]
            assert [n['sql'] for n in now]==[n['sql'] for n in base]
            if a!='independent' and any(n['packets'] for n in now):
                receivers[a]['message_turns']+=1
                receivers[a]['recipient_slots']+=sum(bool(n['packets']) for n in now)
        prev=grouped[did]
        routed,conflicts=route([n['state'] for n in trace[did]['independent'][tid-1]],
                       row['q'],prev[-1]['q'],tid,report_conflicts=True) if tid else ([[]]*4,[])
        prev.append(dict(q=row['q'],ts=row['arms']['independent']['label']['ts'],
                         routed=any(routed),conflicts=bool(conflicts)))
    for rs in grouped.values():
        first=next((i for i,r in enumerate(rs) if r['routed']),None)
        bad=next((i for i,r in enumerate(rs) if not r['ts']),None)
        diagnostic['possible_message_turns']+=sum(r['routed'] for r in rs)
        diagnostic['blocked_conflict_turns']+=sum(r['conflicts'] for r in rs)
        if bad is not None:
            diagnostic['failed_dialogues']+=1
            diagnostic['first_wrong_is_turn0']+=bad==0
            diagnostic['no_edge_in_dialogue']+=first is None
            diagnostic['first_edge_after_first_error']+=first is not None and first>bad
            diagnostic['first_edge_no_later_than_first_error']+=first is not None and first<=bad
        else:
            diagnostic['all_correct_with_possible_message']+=first is not None
            diagnostic['all_correct_with_rejected_conflict']+=any(r['conflicts'] for r in rs)
    output=dict(dialogues=template['dialogues'],turns=template['turns'],scores=scores,diagnostic=diagnostic,
                receivers=receivers,comparisons={f'{a}-{b}':dict(IM=[0,0],QM=[0,0],coverage=[0,0],flips=[])
                for a,b in (('fact','independent'),('structured','independent'),('structured','fact'))},
                verification='same raw candidate SQL as independent on every slot and turn')
    (root/f'complete_{ds}.json').write_text(json.dumps(output,indent=1))

if __name__=='__main__':
    for folder in (HERE,HERE/'enriched'):
        for ds in ('sparc','cosql'):
            if (folder/f'complete_{ds}.json').exists():
                run(folder,ds)
