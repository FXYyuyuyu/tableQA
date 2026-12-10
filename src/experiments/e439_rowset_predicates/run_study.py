"""Test predicate restoration with ordinary P3, with and without changing its next prompt."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'e438_rowset_generation'
sys.path.insert(0,str(PRIOR))
import generate as gen
from predicates import propose,DECISION,accepted


def request(kind,msgs,budget,port):
    # Read through to exactly identical requests from the preceding comparison.
    # The digest includes the full body and sampling parameters.
    body=dict(model='Qwen3-8B',messages=msgs,temperature=0,top_p=1,max_tokens=budget,
              chat_template_kwargs=dict(enable_thinking=False))
    key=gen.digest([kind,body])
    old=PRIOR/'requests'/(key+'.json')
    if old.exists():
        r=gen.read(old)
        assert r['body']==body
        return key,r
    return gen.request(kind,msgs,budget,port,HERE)


def dialogue(job):
    split,ds,d,cfg,prompter,tok,schema=job
    name=f"{split}-{ds}-{d['did']}.json"
    original=gen.read(PRIOR/'dialogs'/name)
    dest=HERE/'dialogs'/name
    if dest.exists():
        assert [r['q'] for r in gen.read(dest)]==d['qs']
        return
    db=d['db']
    path=gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    closed=gen.DialogueState(str(d['did']),db)
    port=8017+int(d['did'])%2
    rows=[]
    for j,r in enumerate(original):
        plain=r['arms']['plain']
        localprev=plain['prev']
        closedprev=closed.commits[-1].pred_sql if j else ''
        def choose(prev):
            if prev==localprev:
                raw,keys=plain['sql'],plain['direct']
            else:
                client=gen.P3Client(tok,port,request)
                reply=gen.edit(cfg,client,prompter,closed,db,r['q'],None)
                raw=gen.snap_literals(gen.structured_postprocess(reply,str(path)),gen.build_value_map(str(path)))
                keys=client.ids
            qs=d['qs'][:j+1]
            suggestion,why=propose(prev,raw,qs,schema,path)
            selected=raw
            plan=None
            if suggestion:
                suggested,filters=suggestion
                context=dict(earlier_questions=qs[:-1],final_question=qs[-1],previous_prediction=prev,
                             current_prediction=raw,missing_filters=filters)
                msgs=[dict(role='system',content=DECISION),dict(role='user',content=json.dumps(context,ensure_ascii=False))]
                plan,reply=request('scope',msgs,128,port)
                try:
                    packet=json.loads(reply['text']) if reply['finish']=='stop' else None
                except ValueError:
                    packet=None
                if accepted(packet,qs[-1]):
                    selected,why=suggested,'inherited'
                else:
                    why='rejected'
            return dict(sql=selected,prev=prev,direct=keys,plan=plan,origin='predicate',reason=why,raw=raw,
                        proposal=suggestion[0] if suggestion else None)
        local=choose(localprev)
        actual=local if localprev==closedprev else choose(closedprev)
        closed.commit(j,r['q'],actual['sql'],actual['sql'])
        rows.append(dict(did=r['did'],tid=j,db=db,q=r['q'],arms=dict(plain=plain,local=local,closed=actual)))
    gen.write(dest,rows)


def main():
    for s in ('requests','dialogs'):
        (HERE/s).mkdir(exist_ok=True)
    tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds,run in gen.RUNS.items():
        cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/run/'config.yaml'))
        prompter=gen.make_prompter(cfg)
        schemas={}
        for meta in gen.read(gen.ROOT/'data'/ds/'tables.json'):
            cols=defaultdict(list)
            for i,c in meta['column_names_original']:
                if i>=0:
                    cols[meta['table_names_original'][i].lower()].append(c)
            schemas[meta['db_id']]=cols
        jobs=[]
        for panel in sorted(PRIOR.glob(f'panel_*_{ds}.json')):
            dsrows=gen.read(panel)
            gen.write(HERE/panel.name,dsrows)
            split=panel.stem.split('_')[1]
            jobs.extend((split,ds,d,cfg,prompter,tok,schemas[d['db']]) for d in dsrows)
        with ThreadPoolExecutor(20) as pool:
            list(pool.map(dialogue,jobs))
        print(ds,len(jobs),flush=True)


if __name__=='__main__':
    main()
