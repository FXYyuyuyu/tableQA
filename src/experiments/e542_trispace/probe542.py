"""Matched six-call private/peer revision on a small frozen subset of P0."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
from pathlib import Path
import sys

from run542 import HERE,EXAMPLES,panel,read,send,write,ROLES
from units import observations,dedup
from drafts import schema,relation_draft

def run(ds):
    data,_=panel(ds,16)
    eligible=read(HERE/f'plan_{ds}.json')
    ids=sorted(eligible,key=lambda d:hashlib.sha256(f'542/six/v1/{ds}/{d}'.encode()).digest())[:8]
    root=HERE/'six'
    root.mkdir(exist_ok=True)
    plan=root/f'plan_{ds}.json'
    if plan.exists():
        assert read(plan)==ids
    else:
        write(plan,ids)
    out=root/'rollouts'/ds
    out.mkdir(parents=True,exist_ok=True)
    def work(did):
        path=out/f'{did}.json'
        if path.exists():
            return did
        first=read(HERE/'rollouts'/ds/f'{did}.json')
        questions=[r['q'] for r in data[did]]
        db=data[did][0]['db']
        schema_info=schema(ds,db)
        results=[]
        for tid,step in enumerate(first):
            candidates={role:step[role] if role!='L' else step['L']['private'] for role in ROLES}
            current=questions[tid]
            probes=observations(ds,db,[v['sql'] for v in candidates.values()])
            result={'initial':candidates,'revised':{'own':{},'peer':{}},'probes':probes}
            for role in ROLES:
                chosen=candidates[role]
                peer=dedup([u for other,v in candidates.items() if role!=other for u in v['units']])[:5]
                common=dict(schema=schema_info,examples=EXAMPLES,prior_user_turns=questions[:tid],
                            current_user_turn=current,turn=tid,current_key_paths=relation_draft(schema_info,current),
                            database_probes=probes,revision=dict(current_draft=chosen['sql'],draft_state=chosen['state'],
                            instruction='Reassess your draft and independently generate the best SQL. Retain the draft if it is already appropriate.'))
                for arm in ('own','peer'):
                    received=peer if arm=='peer' else []
                    node=send(ds,did,role,dict(common,peer_units=received))
                    result['revised'][arm][role]=dict(node,received=received)
            results.append(result)
        write(path,results)
        return did
    with ThreadPoolExecutor(12) as pool:
        fs=[pool.submit(work,did) for did in ids]
        for k,f in enumerate(as_completed(fs),1):
            print(ds,'six',f.result(),k,len(ids),flush=True)
if __name__=='__main__':
    run(sys.argv[1])
