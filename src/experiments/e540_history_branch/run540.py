"""Roll a parallel native P7 branch from a frozen, identical private prefix."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from plan540 import HERE, BASE, RECEIVER, archive, chains, read

sys.path.insert(0,str(BASE/'e482_niche_mutation'))
from empty482 import G, commit, configure, native, setup_slots
from history import replace_sql
from mtsql.state.sql_state import extract
from openai import OpenAI

ARMS=('B','C','D')
CHECK=("Check exactly which earlier restrictions and output fields the latest user still needs. "
       "Separate the returned expressions from fields used to filter, sort or group. "
       "Keep the original response format.")
SHARED=("One independent historical interpretation is available for comparison. It can be wrong. "
        "Use it only if the earlier and latest user wording justify the change. Compare the private "
        "and alternative histories before solving. Pay special attention to the entity binding, "
        "preserved restrictions, and requested output.")

def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False))
    tmp.replace(path)

def message(edge):
    packet={k:v for k,v in edge.items() if k in (
        'previous_question','source_differences','own_components','preview','explicit_old_literals','explicit_old_fields')}
    return '\n'+SHARED+'\n'+json.dumps(packet,ensure_ascii=False)

def run(ds,panel):
    plan=read(HERE/f'frozen_{ds}.json')[panel]
    old=archive(ds)
    out=HERE/'rollouts'/panel/ds
    out.mkdir(parents=True,exist_ok=True)
    native.HERE=HERE
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    tok,cfgs,prompts=setup_slots(ds,(RECEIVER,))
    cfg,prompt=cfgs[RECEIVER],prompts[RECEIVER]
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=500,max_retries=1)
            for p in (8017,8018)]
    def work(did,item):
        edge=item['edge']
        if not edge:return
        d=old[did]
        db=d['db']
        first=edge['tid']
        dst=out/f'{did}.json'
        if dst.exists():
            file=read(dst)
            assert file['first']==first and len(file['turns'])==item['turns']-first
            return
        tr=[chains(d,t) for t in range(item['turns'])]
        qs=[t[0]['question'] for t in tr]
        conv=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in qs])
        prefix=[commit(t[RECEIVER]) for t in tr[:first]]
        states={a:G.DialogueState(dialog_id=did,db_id=db,commits=list(prefix)) for a in ARMS}
        output=[]
        for t in range(first,len(tr)):
            step={}
            for a in ARMS:
                state=states[a]
                hint=CHECK+(message(edge) if a=='C' and t==first else '')
                source=state.commits[-1] if a=='D' and t==first else None
                fallback=False
                if source is not None:
                    donor=edge['donor_sql']
                    try:
                        new_text=replace_sql(source.carried_text,donor,source.pred_sql)
                    except ValueError:
                        fallback=True
                        new_text=(source.carried_text or '').rstrip()+'\nSQL: '+donor
                    state.commits[-1]=replace(source,pred_sql=donor,carried_text=new_text,
                                               sql_state=extract(donor).to_dict())
                llm=native.SingleCall(models[(int(did)+RECEIVER)%2],tok,cfg,hint,ds)
                configure(cfg,db)
                trace=G._run_turn(cfg,llm,prompt,state,int(did),conv,t)
                if source is not None:
                    state.commits[-2]=source
                assert llm.key and len(state.commits)==t+1
                usage=read(HERE/'requests'/ds/f'{llm.key}.json')['usage']
                step[a]=dict(sql=trace['pred_sql'] or '',request=llm.key,usage=usage,history_text_fallback=fallback)
            output.append(step)
        write(dst,dict(db=db,did=did,first=first,turns=output))
        print(ds,panel,did,'done',flush=True)
    try:
        with ThreadPoolExecutor(int(os.getenv('WORKERS','18'))) as pool:
            pending=[pool.submit(work,did,item) for did,item in plan.items() if item['edge']]
            for f in as_completed(pending):f.result()
    finally:
        for m in models:m.close()

if __name__=='__main__':
    run(*sys.argv[1:])
