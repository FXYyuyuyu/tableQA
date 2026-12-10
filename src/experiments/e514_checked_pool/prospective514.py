"""A third, fixed-domain cohort with paraphrased continuations."""
import json,httpx
import checked514 as ch
import fresh514 as fresh
import continuation514 as cont
import nextrepair514 as repair
from feedback514 import solve
HERE=ch.HERE
DOMAINS=[('fieldtrials','plots','plot','plot_id','readings','reading','units','sector','reading year','reading units'),
         ('residences','houses','house','house_id','repairs','repair','hours','district','repair year','repair hours'),
         ('harbors','piers','pier','pier_id','visits','visit','minutes','zone','visit year','visit minutes')]
original=cont.continuation
def rephrase(last):
    cols,_,g=original(last)
    q={'member_name, total':'What is the highest total appearing anywhere in that last result?',
       'member_name':'Counting each output row once, how long is that last list of names?',
       'n':'Increase that last reported number by one. What is the new number?',
       'member_id, n':'In that last table, how many entries show a zero count?'}[cols]
    return cols,q,g
if __name__=='__main__':
    root=HERE/'prospective';fresh.HERE=root;fresh.DOMAINS=DOMAINS;fresh.main()
    data=solve(ch.read(root/'views.json'),root,DOMAINS,allow_feedback=False)
    (HERE/'strict_prospective.json').write_text(json.dumps(data,indent=1))
    cont.continuation=rephrase
    with httpx.Client(trust_env=False,timeout=150) as client:
        nxt=cont.evaluate(root,DOMAINS,'prospective',client)
    (root/'continuation.json').write_text(json.dumps(nxt,indent=1))
    result=repair.evaluate(root,data,nxt);(root/'repair.json').write_text(json.dumps(result,indent=1))
    docs={d['family']:d for d in ch.read(root/'dialogues.json')}
    (root/'eight_turn_dialogues.json').write_text(json.dumps([dict(family=r['family'],branch=r['kind'],db=docs[r['family']]['db'],ddl=docs[r['family']]['ddl'],turns=docs[r['family']]['turns']+[dict(q=r['q'],gold=r['gold'])]) for r in nxt],indent=1))
