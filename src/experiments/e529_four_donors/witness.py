"""On the first verified split, share one independently corroborated field role."""
import json
import re
from pathlib import Path
import sys

ds=sys.argv[1]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e525_compact_gap'))
import transfer525 as trial
sys.path.insert(0,str(HERE.parent/'e526_specialized_trio'))
from disagreement_audit import fields
from policy526 import request_text
gen=trial.gen
folder=HERE/ds
trial.HERE=folder/'witness'
trial.HERE.mkdir(exist_ok=True)
trial.DS=ds
trial.ARMS=('pulse',)
facts={}

def evidence(db,sql,join,q):
    sources={k:fields(ds,db,sql[k]) for k in (0,2,5)}
    shared=sources[2]&sources[join]-sources[5-join]
    tokens=lambda s:re.findall(r'[a-z0-9]+',s.lower())
    words=' '+' '.join(tokens(request_text(q)))+' '
    hits=[]
    for t,c,role in shared:
        phrase=' '.join(tokens(c))
        if len(phrase)<3 or ' '+phrase+' ' not in words:
            continue
        hits.append((t,c,role,phrase))
    if not hits:return None
    t,c,role,phrase=min(hits,key=lambda x:(-len(x[3]),x))
    return dict(phrase=phrase,table=t,column=c,clause=role)

def plan():
    dialogs={d['did']:d for d in gen.snapshots(ds)}
    base=gen.read(folder/'transfer_plan.json')['selected']
    active={}
    joins={(r['did'],r['tid']):r['joined'] for r in gen.read(folder/'gate_rows.json') if r['distinct']}
    for did,v in base.items():
        tid=v['first'];d=dialogs[did]
        tr=gen.chains(d['turns'][tid])
        f=evidence(d['db'],gen.sqls(tr),joins[did,tid],tr[0]['question'])
        if f:
            facts[did]=f
            active[did]=v
    gen.write(trial.HERE/'facts.json',facts)
    print(ds,'witness',len(active),flush=True)
    return dialogs,active

def message(ds,did,db,tid,options,prior,words,question):
    return ('Check the role of this field against the current request. Independent executable '
            'queries use it in the following clause. The wording may require another role. '
            'Resolve the dialogue independently and keep your normal output format.\n'
            +json.dumps(facts[did]))
trial.plan=plan
gen.message=message
if __name__=='__main__':
    trial.run()
