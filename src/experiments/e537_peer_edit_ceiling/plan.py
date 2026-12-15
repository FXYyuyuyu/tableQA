"""Generate a gold-blind proposal manifest for all compact three-chain dialogues."""
from collections import Counter
import json
from pathlib import Path
import sys

from edits import bound, execute, key, propose

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
FIELDS=('did','tid','db','q')

def select(ds,row,edges,category=None,peer=False):
    # Change only the submitted candidate, and only if all admitted edges
    # propose one identical edit. Guard-rewritten submissions must themselves
    # structurally match an archived recipient.
    tree=bound(ds,row['db'],row['chosen'])
    if tree is None:
        return row['chosen']
    slots={i for i,s in enumerate(row['slots']) if key(bound(ds,row['db'],s))==key(tree)}
    valid=[edge for edge in edges if (peer or edge['sender']==edge['recipient']) and edge['recipient'] in slots
           and (category is None or edge['type']==category)]
    by_sql={edge['sql']:edge for edge in valid}
    if len(by_sql)!=1:
        return row['chosen']
    sql=next(iter(by_sql))
    if execute(ds,row['db'],sql)[1]==execute(ds,row['db'],row['chosen'])[1]:
        return row['chosen']
    return sql

def plan(ds):
    source=json.loads((BASE/f'e523_compact_roster/rows_full_{ds}.json').read_text())
    rows=[dict({k:r[k] for k in FIELDS},**{k:r['arms']['P167'][k] for k in ('slots','chosen')}) for r in source]
    prev={}
    counts=Counter()
    for r in rows:
        old=prev.get(r['did'])
        edges=[]
        if old:
            assert old['tid']==r['tid']-1
            counts['followups']+=1
            counts['no_parseable_recipient']+=not any(bound(ds,r['db'],s) is not None for s in r['slots'])
            for j,receiver in enumerate(r['slots']):
                for i,sender in enumerate(old['slots']):
                    for item in propose(ds,r['db'],sender,receiver,r['q'],old['q']):
                        edges.append(dict(item,sender=i,recipient=j,history_sql=sender,recipient_sql=receiver))
        prev[r['did']]=r
        r['edges']=edges
        r['selected']={t:{'own':select(ds,r,edges,t),'peer':select(ds,r,edges,t,peer=True)}
                       for t in ('display','comparison','entity',None)}
        counts['proposal_turns']+=bool(edges)
        counts['peer_edges']+=sum(e['sender']!=e['recipient'] for e in edges)
        counts['own_edges']+=sum(e['sender']==e['recipient'] for e in edges)
    (HERE/f'plan_{ds}.json').write_text(json.dumps(dict(counts=counts,rows=rows),ensure_ascii=False,indent=1))
    print(ds,counts,flush=True)

if __name__=='__main__':
    plan(sys.argv[1])
