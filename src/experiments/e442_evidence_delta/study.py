from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path[:0]=[str(EXPS/'e438_rowset_generation'),str(EXPS/'e441_typed_list')]
import generate as gen
from typed_state import update
from evidence import Schema,cues,make_delta,render

ARMS=('plain','masked','own','shared','step','typed')
ORIGINALS=[EXPS/name/'requests' for name in ('e438_rowset_generation','e439_rowset_predicates','e440_list_memory','e441_typed_list')]


def request(kind,messages,budget,port):
    body=dict(model='Qwen3-8B',messages=messages,temperature=0,top_p=1,max_tokens=budget,
              chat_template_kwargs=dict(enable_thinking=False))
    key=gen.digest([kind,body])
    for folder in ORIGINALS:
        path=folder/(key+'.json')
        if path.is_file():
            packet=gen.read(path)
            assert packet['body']==body
            return key,packet
    return gen.request(kind,messages,budget,port,HERE)


def peers(chains):
    return [(f'P{k}',tr['pred_sql']) for k,tr in enumerate(chains,1) if k!=3]


def fold(db):
    return 'AB'[int(gen.digest(['e442-db',db]),16)%2]


def panels(ds,archive,schemas):
    possible=[]
    for d in archive:
        db=d['db']
        prior=[]
        credit=False
        qs=[]
        for j,t in enumerate(d['turns']):
            chain=t['arms']['independent']['chains']
            q=chain[2]['question']
            assert len(chain)==7 and all(c['question']==q for c in chain)
            qs.append(q)
            if cues(q) and any(x['peer'] for x in prior[-2:]):
                credit=True
            if j+1<len(d['turns']):
                prior.append(make_delta(schemas[db],q,chain[2]['pred_sql'],peers(chain),j+1))
        if any(map(cues,qs[1:])):
            possible.append(dict(db=db,did=d['did'],qs=qs,fold=fold(db),peer_opportunity=credit))
    panel=[]
    for f in 'AB':
        group=sorted([d for d in possible if d['fold']==f],key=lambda d:gen.digest(['e442-panel',ds,d['did']]))
        counts=Counter()
        taken=set()
        for priority,limit in ((True,15),(False,30)):
            for d in group:
                if len(taken)>=limit:
                    break
                if counts[d['db']]<2 and d['did'] not in taken and (not priority or d['peer_opportunity']):
                    taken.add(d['did'])
                    counts[d['db']]+=1
                    panel.append(d)
    gen.write(HERE/f'panel_mirror_{ds}.json',panel)
    print('panel',ds,len(possible),sum(d['peer_opportunity'] for d in possible),len(panel),flush=True)
    return panel


def run(d,record,schema,ds,cfg,prompter,tok,prefix='mirror'):
    path=HERE/'dialogs'/f"{prefix}-{ds}-{d['did']}.json"
    if path.exists():
        assert [r['q'] for r in gen.read(path)]==d['qs']
        return
    states={a:gen.DialogueState(str(d['did']),d['db']) for a in ARMS if a!='step'}
    history={a:[] for a in states}
    memory=None
    out=[]
    for j,(q,t) in enumerate(zip(d['qs'],record['turns'])):
        chain=t['arms']['independent']['chains']
        assert all(k['question']==q for k in chain)
        outputs={}
        for a in ARMS:
            source='plain' if a=='step' else a
            state=states[source]
            h=history[source][-2:]
            mode='shared' if a=='step' else 'plain' if a=='typed' else a
            note=render(h,q,mode)
            state._fb_note=note
            prev=state.commits[-1].pred_sql if j else ''
            client=gen.P3Client(tok,8017+int(d['did'])%2,request)
            response=gen.edit(cfg,client,prompter,state,d['db'],q,None)
            sql=gen.structured_postprocess(response,str(schema.database))
            raw=gen.snap_literals(sql,gen.build_value_map(str(schema.database)))
            sql=raw
            why='generate'
            if a=='typed':
                sql,why,memory,_=update(q,raw,prev,memory,j,schema.columns,schema.database,True)
            outputs[a]=dict(sql=sql,raw=raw,prev=prev,request=client.ids[0],note=note,reason=why)
            assert len(client.ids)==1
        deltas={}
        for a,state in states.items():
            sql=outputs[a]['sql']
            state.commit(j,q,sql,sql)
            delta=make_delta(schema,q,sql,peers(chain),j+1)
            deltas[a]=delta
            history[a].append(delta)
        out.append(dict(did=d['did'],tid=j,db=d['db'],q=q,arms=outputs,deltas=deltas))
    gen.write(path,out)


def main():
    import json
    (HERE/'dialogs').mkdir(exist_ok=True)
    (HERE/'requests').mkdir(exist_ok=True)
    tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in gen.RUNS:
        archive=[json.loads(line) for line in (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()]
        ref={d['did']:d for d in archive}
        schemas={m['db_id']:Schema(m,gen.ROOT/'data'/ds/'database'/m['db_id']/(m['db_id']+'.sqlite'))
                 for m in gen.read(gen.ROOT/'data'/ds/'tables.json')}
        panel=panels(ds,archive,schemas)
        cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/gen.RUNS[ds]/'config.yaml'))
        assert cfg.model=='Qwen3-8B' and not cfg.think and not cfg.edit_anchor and cfg.gen_mode=='edit'
        prompter=gen.make_prompter(cfg)
        with ThreadPoolExecutor(18) as pool:
            list(pool.map(lambda d:run(d,ref[d['did']],schemas[d['db']],ds,cfg,prompter,tok),panel))
        if ds=='cosql':
            # Known motivating counterexample, tracked separately from the score panel.
            for doc in archive:
                qs=[t['arms']['independent']['chains'][2]['question'] for t in doc['turns']]
                if doc['db']=='swimming' and any('swimmer in the list' in q.lower() for q in qs):
                    run(dict(did=doc['did'],db=doc['db'],qs=qs),doc,schemas[doc['db']],ds,cfg,prompter,tok,'known')
        print('generated',ds,flush=True)

if __name__=='__main__':
    main()
