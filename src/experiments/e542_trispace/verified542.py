"""Post-hoc instance-only replay following the verified professor-rank case."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys

from run542 import HERE,EXAMPLES,panel,read,send,write
from units import phrase,visible_user
from drafts import schema

def run(ds):
    data,_=panel(ds,16)
    ids=read(HERE/f'plan_{ds}.json')
    root=HERE/'verified'
    out=root/'rollouts'/ds
    out.mkdir(parents=True,exist_ok=True)
    write(root/f'plan_{ds}.json',ids)
    def work(did):
        path=out/f'{did}.json'
        if path.exists():
            return did
        trace=read(HERE/'rollouts'/ds/f'{did}.json')
        db=data[did][0]['db']
        questions=[r['q'] for r in data[did]]
        relations=schema(ds,db)
        previous={}
        ever_sent=False
        result=[]
        for tid,t in enumerate(trace):
            q=questions[tid]
            items=[z for z in t['E']['units'] if z['evidence']['type']=='verified_database_value' and
                   z['value']['comparison']=='eq' and any(phrase(text,z['value']['literal']) for text in visible_user(q))][:3]
            private=t['L']['private']
            ever_sent|=bool(items)
            if ever_sent:
                n=send(ds,did,'L',dict(schema=relations,examples=EXAMPLES,prior_user_turns=questions[:tid],
                    current_user_turn=q,turn=tid,private_sql=previous.get('sql',''),private_state=previous.get('state',''),
                    database_probes=t['probes'],peer_units=items))
                n['received']=items
            else:
                n=private
            result.append(dict(t,L=dict(private=private,verified=n)))
            previous=n
        write(path,result)
        return did
    with ThreadPoolExecutor(12) as pool:
        fs=[pool.submit(work,did) for did in ids]
        for i,f in enumerate(as_completed(fs),1):
            print(ds,'verified',f.result(),i,len(ids),flush=True)
if __name__=='__main__':
    run(sys.argv[1])
