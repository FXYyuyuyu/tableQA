"""Matched end-to-end rollouts of three reciprocal candidate chains."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

from messages import records, route, fingerprint, INSTRUCTION

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e531_reconstructed'))
from run531 import (BASE_HINTS, dialogs, setup_slots, G, native, OpenAI, configure,
                    _value_hint_line, SLOTS)

def select_panel(ds, data, name):
    if name=='full':
        return list(data)
    prior = [HERE.parent/'e531_reconstructed'/f'plan_{ds}.json',
             HERE.parent/'e533_receiver_holdout'/'donors'/f'plan_{ds}.json']
    used = {data[d][0]['db'] for file in prior for d in json.loads(file.read_text())}
    key = lambda s: hashlib.sha256(f'536/{ds}/{s}'.encode()).digest()
    ids = sorted(data,key=key)
    if name=='enriched':
        prior_panel = json.loads((HERE/'panel'/f'plan_{ds}.json').read_text())
        used.update(data[d][0]['db'] for d in prior_panel)
        proxy = json.loads((HERE/f'archive_gate_{ds}.json').read_text())
        hits = set(proxy['dialogues'])
        ids = [d for d in ids if d in hits]
    min_turns = 2 if name=='enriched' else 3
    eligible = [d for d in ids if len(data[d])>=min_turns and data[d][0]['db'] not in used]
    selected = list({data[d][0]['db']: d for d in reversed(eligible)}.values())
    return sorted(selected,key=key)[:int(os.getenv('PANEL_SIZE','24'))]

def run(ds, name):
    output = HERE/name
    folder = output/'rollouts'/ds
    folder.mkdir(parents=True,exist_ok=True)
    (output/'requests'/ds).mkdir(parents=True,exist_ok=True)
    native.HERE=output
    data = dialogs(ds)
    ids = select_panel(ds,data,name)
    (output/f'plan_{ds}.json').write_text(json.dumps(ids))
    tok,cfgs,pro=setup_slots(ds,(1,2,6))
    for k in (0,3,4):
        cfgs[k]=G.RunConfig.from_yaml(str(native.gen.R/'src'/'runs'/native.gen.RUNS[ds][k]/'config.yaml'))
    config=(
        replace(cfgs[1],lesson_bank=cfgs[0].lesson_bank,lesson_scope=cfgs[0].lesson_scope,
                answer_shape=cfgs[3].answer_shape,answer_shape_scope=cfgs[3].answer_shape_scope),
        replace(cfgs[2],think=cfgs[4].think,chain_shape_fix=True,answer_shape=True,answer_shape_scope='all'),
        replace(cfgs[6],chainrw_prev_sql=False,chainrw_checklist=False,chain_shape_fix=True),
    )
    prompts=tuple(pro[k] for k in (1,2,6))
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=600,max_retries=1)
            for p in (8017,8018)]
    def work(did):
        target=folder/f'{did}.json'
        if target.exists():
            assert len(json.loads(target.read_text()))==len(data[did])
            return
        rows=data[did]
        db=rows[0]['db']
        conv=dict(database_id=db,interaction=[dict(utterance=r['q'],query='') for r in rows])
        states={a:[G.DialogueState(dialog_id=did,db_id=db) for _ in config] for a in ('roles','own','peer')}
        result=[]
        for tid,row in enumerate(rows):
            step={}
            q = row['q']
            q_history=[r['q'] for r in rows[:tid]]
            hints=_value_hint_line(ds,db,q,max_items=4) if cfgs[3].value_hints else ''
            for arm in states:
                prev=result[-1][arm] if tid else []
                edges=route(prev,q,rows[tid-1]['q'],arm=='peer') if tid and arm!='roles' else [([],[],[])]*len(config)
                step[arm]=[]
                for k,(cfg,prompt,state,edge) in enumerate(zip(config,prompts,states[arm],edges)):
                    own,borrowed,senders=edge
                    hint=BASE_HINTS[k]
                    if k==0 and hints:
                        hint+='\n'+hints
                    if k==2 and q_history:
                        hint+='\nPrior user questions: '+json.dumps(q_history,ensure_ascii=False)
                    if own or borrowed:
                        hint+='\n'+INSTRUCTION+'\n'+json.dumps(dict(local=own,peer=borrowed),ensure_ascii=False)
                    llm=native.SingleCall(models[(int(did)+k)%2],tok,cfg,hint,ds)
                    configure(cfg,db)
                    trace=G._run_turn(cfg,llm,prompt,state,int(did),conv,tid)
                    assert llm.key and len(state.commits)==tid+1
                    sql=trace['pred_sql'] or ''
                    received=set(prev[k]['received']) if prev else set()
                    received.update(fingerprint(f) for f in borrowed)
                    step[arm].append(dict(slot=SLOTS[k]+1,request=llm.key,sql=sql,records=records(ds,db,sql,q),
                                          own=own,borrowed=borrowed,source=SLOTS[senders[0]]+1 if senders else None,
                                          senders=[SLOTS[s]+1 for s in senders],received=sorted(received)))
            if not tid:
                assert len({tuple(n['request'] for n in value) for value in step.values()})==1
            result.append(step)
        temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(result,ensure_ascii=False))
        temp.replace(target)
        print(ds,did,'complete',flush=True)
    try:
        with ThreadPoolExecutor(int(os.getenv('WORKERS','24'))) as pool:
            list(pool.map(work,ids))
    finally:
        for model in models:
            model.close()

if __name__=='__main__':
    run(*sys.argv[1:])
