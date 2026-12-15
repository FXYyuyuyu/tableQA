"""Remove proposals whose component is already used inside a Boolean branch."""
from collections import Counter
import json
import sys

from edits import bound, exp, key, simple_filters
from plan import HERE, select

def valid(ds,db,edge):
    if edge['operation']!='keep_comparison':
        return True
    now=bound(ds,db,edge['recipient_sql'])
    where=now.args.get('where')
    if not where:
        return True
    old=bound(ds,db,edge['history_sql'])
    historical=next(p for _,p in simple_filters(old) if key(p)==edge['history_binding'])
    return not any(key(col)==key(historical.left) for col in where.find_all(exp.Column))

def replay(ds):
    payload=json.loads((HERE/f'plan_{ds}.json').read_text())
    counts=Counter(followups=payload['counts']['followups'],
                   no_parseable_recipient=payload['counts']['no_parseable_recipient'])
    for row in payload['rows']:
        edges=[e for e in row['edges'] if valid(ds,row['db'],e)]
        counts['dropped_edges']+=len(row['edges'])-len(edges)
        row['edges']=edges
        row['selected']={t:{'own':select(ds,row,edges,t),'peer':select(ds,row,edges,t,peer=True)}
                         for t in ('display','comparison','entity',None)}
        counts['proposal_turns']+=bool(edges)
        counts['peer_edges']+=sum(e['sender']!=e['recipient'] for e in edges)
        counts['own_edges']+=sum(e['sender']==e['recipient'] for e in edges)
    payload['counts']=counts
    (HERE/f'plan_{ds}_guarded.json').write_text(json.dumps(payload,ensure_ascii=False,indent=1))

if __name__=='__main__':
    replay(sys.argv[1])
