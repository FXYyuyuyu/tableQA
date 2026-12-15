"""Find two independently necessary component proposals ordered by shared entity."""
from collections import Counter
import json
import sys

from run544 import HERE,EXPS,write
from semantics import identify,prepare_turn,bound,exp,has_binding,source_cards,rewrite,noun_anchor,user_text


def complementary(ds,db,questions,tid,donors):
    if not tid:
        return []
    earlier=user_text(questions[tid-1])
    q=user_text(questions[tid])
    first, seven=donors
    a,b=(bound(ds,db,x['sql']) for x in donors)
    if a is None or b is None:
        return []
    cards1=source_cards(ds,db,first['sql'],questions[tid],tid,'P1',first['response'])
    cards7=source_cards(ds,db,seven['sql'],questions[tid],tid,'P7',seven['response'])
    sc=rewrite(seven['response'])
    if not sc:
        return []
    # Each supplied component must be absent in the other donor's parseable
    # query. The first proof family requires a common physical table.
    table=lambda card:card['fields'][0].split('.')[0].strip('"')
    result=[]
    for bind in cards1:
        if bind['kind']!='value' or has_binding(ds,db,seven['sql'],bind):
            continue
        for req in cards7:
            if req['kind'] not in ('display','operation') or has_binding(ds,db,first['sql'],req):
                continue
            if table(bind)!=table(req):
                continue
            anchor=noun_anchor(q,sc,earlier,table(req),req['quote'])
            if not anchor or bind['quote']==req['quote']:
                continue
            filter_op,_=identify(questions[tid],'value',True)
            output_op,_=identify(questions[tid],req['kind'],True)
            # "UNKNOWN" is legal for the ancillary role, never permission
            # to affect existing filter or projection.
            if (filter_op not in ('ADD','KEEP','RESET') or
                    output_op not in ('ADD','REPLACE','RESET')):
                continue
            result.append(dict(p1=bind,p7=req,operations=[filter_op,output_op],
                               common_table=table(bind),entity=anchor,rewrite=sc))
    return result


def audit(ds):
    # This is an exploratory capacity census, independent of TS.
    src=EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl'
    counts=Counter()
    events=[]
    with src.open() as fp:
        for dialog in map(json.loads,fp):
            did,db=dialog['did'],dialog['db']
            seq=[t['arms']['independent']['chains'] for t in dialog['turns']]
            questions=[t[0]['question'] for t in seq]
            for i,t in enumerate(seq):
                if not i:
                    continue
                counts['followups']+=1
                producers=[dict(sql=t[k]['pred_sql'],response=t[k]['response']) for k in (0,6)]
                result=complementary(ds,db,questions,i,producers)
                if result:
                    events.append(dict(did=did,tid=i,db=db,q=questions[i],joint=result))
                    counts['joint_routes']+=1
    write(HERE/f'complement_audit_{ds}.json',dict(counts=counts,events=events))
    print(ds,counts,flush=True)

if __name__=='__main__':
    audit(sys.argv[1])
