"""Produce private REL, OPS and REQ drafts with the native three scaffolds."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e544_scoped_collaboration'))
from run544 import archive,configure,G,native,OpenAI,read,write,setup_slots,data_without_labels
from holdout544 import KNOWN

ARMS={'hetero':('r','o','j'), 'homo':('j1','j6','j')}
SLOTS={'r':0,'o':5,'j':6,'j1':0,'j6':5}
PREFIX=('Keep your usual native solving and output format. Also emit exactly one compact line '
        'immediately before the final SQL line, after deciding your intermediate plan. '
        'The line must be a JSON object after the indicated label, with no Markdown. '
        'Use schema-qualified column names where possible, and ? for unresolved components. '
        'The sketch can be incomplete. Then independently solve the entire request and output the full SQL. ')
INSTRUCTION={
 'r':PREFIX+('Work out the population before designing its output. '
              'REL: {"object":"base table","keys":["table.column"],"from":"table JOIN table ON ...",'
              '"where":"complete row filter without WHERE, or empty","change":"KEEP/ADD/REPLACE/REMOVE/RESET/?"}. '
              'Represent the whole Boolean scope, including negative or alternative branches; the key identifies the requested entity.'),
 'o':PREFIX+('Work out the requested answer shape and operation before assembling entity restrictions. '
              'DRAFT_OPS: {"object":"base table or ?","select":"projection list including DISTINCT if needed",'
              '"group":"group keys or empty","having":"group condition or empty","order":"order expressions or empty",'
              '"limit":"integer or empty","change":"KEEP/ADD/REPLACE/REMOVE/RESET/?"}. '
              'Specify the full aggregate expressions and the intended unit; do not put row filters in this draft.'),
 'j':PREFIX+('Reconstruct a self-contained joint request from the conversation first. '
              'REQ: {"request":"self-contained wording","object":"base table","keys":["table.column"],'
              '"from":"table JOIN table ON ...","where":"row condition or empty",'
              '"select":"projection list","group":"group keys or empty","having":"group condition or empty",'
              '"order":"order expressions or empty","limit":"integer or empty","change":"KEEP/ADD/REPLACE/REMOVE/RESET/?"}. '
              'Keep the line short and encode only what you can justify.')
}


def freeze(ds):
    data=data_without_labels(ds)
    recent=read(EXPS/'e543_native_evidence'/f'plan_{ds}.json')
    used=set(recent['ids']) | set(KNOWN[ds])
    for file in (EXPS/'e544_scoped_collaboration').glob(f'plan_*_{ds}.json'):
        used.update(read(file))
    dbs={data[d][0][0] for d in used if d in data}
    rank=lambda d: hashlib.sha256(f'545/production/v1/{ds}/{d}'.encode()).digest()
    choices=[d for d in data if d not in used and len(data[d])>=2]
    ordered=sorted(choices,key=lambda d:(data[d][0][0] in dbs, rank(d)))
    # Keep every chosen dialogue intact and prefer databases unused in e543/e544.
    ids=ordered[:32]
    assert len(ids)==32
    panel={d:[{'db':db,'q':q} for db,q in data[d]] for d in ids}
    path=HERE/f'plan_{ds}.json'
    if path.exists():
        assert read(path)==panel
    else:
        write(path,panel)
    print(ds,len(ids),sum(map(len,panel.values())),len({r[0]['db'] for r in panel.values()}),flush=True)


class Session:
    def __init__(self,ds):
        self.ds=ds
        (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
        native.HERE=HERE
        self.tok,self.cfg,self.prompt=setup_slots(ds,(0,5,6))
        self.models=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=480,max_retries=1)
                     for port in (8017,8018)]

    def close(self):
        for client in self.models:
            client.close()

    def call(self,did,db,qs,tid,slot,state,hint):
        cfg=self.cfg[slot]
        configure(cfg,db)
        model=self.models[(int(did)+slot)%2]
        client=native.SingleCall(model,self.tok,cfg,hint,self.ds)
        conv=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in qs])
        start=time.monotonic()
        G._run_turn(cfg,client,self.prompt[slot],state,int(did),conv,tid)
        elapsed=time.monotonic()-start
        result=read(HERE/'requests'/self.ds/f'{client.key}.json')
        node=state.commits[-1]
        return dict(sql=node.pred_sql or '',request=client.key,commit=asdict(node),
                    usage=result['usage'],wall_seconds=elapsed)

def run(ds):
    panel=read(HERE/f'plan_{ds}.json')
    out=HERE/'rollouts'/ds
    out.mkdir(parents=True,exist_ok=True)
    session=Session(ds)

    def generate(did,path):
        target=out/f'{did}-{path}.json'
        if target.exists():
            assert len(read(target))==len(panel[did])
            return
        qs=[r['q'] for r in panel[did]]
        db=panel[did][0]['db']
        state=G.DialogueState(dialog_id=did,db_id=db)
        hint=INSTRUCTION.get(path,INSTRUCTION['j'])
        outputs=[session.call(did,db,qs,t,SLOTS[path],state,hint) for t in range(len(qs))]
        write(target,outputs)

    try:
        with ThreadPoolExecutor(int(os.getenv('WORKERS','22'))) as pool:
            jobs=[pool.submit(generate,did,k) for did in panel for k in SLOTS]
            for i,f in enumerate(as_completed(jobs),1):
                f.result()
                if i%10==0 or i==len(jobs):
                    print(ds,i,len(jobs),flush=True)
    finally:
        session.close()


if __name__=='__main__':
    mode,ds=sys.argv[1:3]
    {'freeze':freeze,'run':run}[mode](ds)
