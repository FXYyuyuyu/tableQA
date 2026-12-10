from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
DEST=HERE
PRIOR=EXPS/'e438_rowset_generation'
LEGACY=EXPS/'e436_display_history'
sys.path.insert(0,str(EXPS/'e439_rowset_predicates'))
import run_study as repair
gen=repair.gen
from list_state import update
sys.path.insert(0,str(EXPS/'e415_paired_scope'))
import trial as legacy_generator


def request(kind,msgs,budget,port):
    body=dict(model='Qwen3-8B',messages=msgs,temperature=0,top_p=1,max_tokens=budget,
              chat_template_kwargs=dict(enable_thinking=False))
    key=gen.digest([kind,body])
    for folder in (PRIOR,repair.HERE,HERE):
        f=folder/'requests'/(key+'.json')
        if f.exists():
            packet=gen.read(f)
            assert packet['body']==body
            return key,packet
    return gen.request(kind,msgs,budget,port,DEST)


def legacy_ordinary(ds,d,j,previous,prior,lookup):
    example=prior[j]['arms']['plain']
    prompt=gen.read(LEGACY/'answers'/(example['request']+'.json'))['input']
    sysmsg,body=prompt
    if j:
        orig=prior[j-1]['arms']['plain']['sql']
        trailer='\nUser '+str(j+1)+': '+d['qs'][j]
        target='Predicted SQL for preceding question:\n'+(orig or '(unavailable)')+trailer
        assert body.endswith(target)
        body=body[:-len(target)]+'Predicted SQL for preceding question:\n'+(previous or '(unavailable)')+trailer
    key=gen.digest([sysmsg,body])
    name='legacy-'+key
    if key in lookup:
        return lookup[key],[name]
    # Call the exact same ordinary generator and parser as the e436 experiment.
    legacy_generator.generate((name,sysmsg,body))
    packet=gen.read(DEST/'answers'/(name+'.json'))
    gen.write(DEST/'requests'/(name+'.json'),dict(kind='legacy_p3free',usage=packet['usage'],input=packet['input'],text=packet['response']))
    return packet['sql'],[name]


def run(job,transform=update):
    split,ds,d,original,cfg,prompter,tok,schema,lookup=job
    dest=DEST/'dialogs'/f"{split}-{ds}-{d['did']}.json"
    if dest.exists():
        assert [r['q'] for r in gen.read(dest)]==d['qs']
        return
    db=d['db']
    path=gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    states={a:gen.DialogueState(str(d['did']),db) for a in ('nearest','closed')}
    memory=None
    output=[]
    for j,r in enumerate(original):
        q=d['qs'][j]
        assert r['q']==q and r['tid']==j
        plain=r['arms']['plain']
        baseprev=original[j-1]['arms']['plain']['sql'] if j else ''
        cache={}
        if split=='legacy':
            def plainkey(arm):
                old=gen.read(LEGACY/'answers'/(r['arms'][arm]['request']+'.json'))
                return 'legacy-'+gen.digest(old['input'])
            cache[baseprev]=(plain['sql'],[plainkey('plain')])
        else:
            cache[baseprev]=(plain['sql'],plain['direct'])
        arms=dict(plain=dict(sql=plain['sql'],prev=baseprev,plan=None,direct=cache[baseprev][1]))
        if split=='legacy':
            hist=r['arms']['history']
            arms['display']=dict(sql=hist['sql'],prev=original[j-1]['arms']['history']['sql'] if j else '',plan=None,
                                 direct=[plainkey('history')],reason=hist['reason'])
        for arm in ('local','nearest','closed'):
            state=states.get(arm)
            prev=state.commits[-1].pred_sql if state and j else baseprev
            if prev not in cache:
                if split=='legacy':
                    cache[prev]=legacy_ordinary(ds,d,j,prev,original,lookup)
                else:
                    client=gen.P3Client(tok,8017+int(d['did'])%2,request)
                    resp=gen.edit(cfg,client,prompter,state,db,q,None)
                    sql=gen.snap_literals(gen.structured_postprocess(resp,str(path)),gen.build_value_map(str(path)))
                    cache[prev]=(sql,client.ids)
            raw,ids=cache[prev]
            pred,why,updated,anchor=transform(q,raw,prev,memory if arm=='closed' else None,j,schema,path,arm=='closed')
            arms[arm]=dict(sql=pred,prev=prev,direct=ids,plan=None,raw=raw,reason=why,origin='list',anchor_turn=anchor)
            if arm=='closed':
                memory=updated
            if state:
                state.commit(j,q,pred,pred)
        output.append(dict(did=d['did'],tid=j,db=db,q=q,arms=arms))
    gen.write(dest,output)


def main(folder=HERE,transform=update):
    global DEST
    DEST=folder
    for f in ('requests','answers','dialogs'):
        (DEST/f).mkdir(exist_ok=True)
    legacy_generator.OUT=DEST
    lookup={}
    duplicates=set()
    for f in [*(LEGACY/'answers').glob('*.json'),*((HERE/'answers').glob('*.json') if DEST!=HERE else [])]:
        p=gen.read(f)
        k=gen.digest(p['input'])
        if k in lookup and lookup[k]!=p['sql']:
            duplicates.add(k)
        lookup[k]=p['sql']
    for k in duplicates:
        del lookup[k]
    tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in gen.RUNS:
        cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/gen.RUNS[ds]/'config.yaml'))
        prompter=gen.make_prompter(cfg)
        schemas={}
        for meta in gen.read(gen.ROOT/'data'/ds/'tables.json'):
            fields=defaultdict(list)
            for i,c in meta['column_names_original']:
                if i>=0:
                    fields[meta['table_names_original'][i].lower()].append(c)
            schemas[meta['db_id']]=fields
        archived=defaultdict(list)
        for r in gen.read(LEGACY/f'transfer_{ds}.json'):
            archived[r['did']].append(r)
        jobs=[]
        for panel in [*sorted(PRIOR.glob(f'panel_*_{ds}.json')),LEGACY/f'panel_{ds}.json']:
            split='legacy' if panel.parent==LEGACY else panel.stem.split('_')[1]
            data=gen.read(panel)
            gen.write(DEST/f'panel_{split}_{ds}.json',data)
            for d in data:
                orig=archived[d['did']] if split=='legacy' else gen.read(PRIOR/'dialogs'/f"{split}-{ds}-{d['did']}.json")
                jobs.append((split,ds,d,orig,cfg,prompter,tok,schemas[d['db']],lookup))
        with ThreadPoolExecutor(16) as workers:
            from functools import partial
            list(workers.map(partial(run,transform=transform),jobs))
        print(ds,len(jobs),flush=True)


if __name__=='__main__':
    main()
