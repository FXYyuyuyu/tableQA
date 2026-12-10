from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import defaultdict
import json,sys,time
import requests
from engine import decode,choose
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e466_candidate_design'))
from generate_design import g,prompter
ARMS=('full','row','view','neutral','flat')
GEN='Answer the latest user utterance in SQLite. Use the schema and conversation. Explicit changes in the latest utterance take precedence. Prior predictions can be wrong. Output one line per requested field, without markdown.'
ROW=("Start from the previous row population and its unit. Apply only changes warranted by the new request, including replacements or exclusions.","Reconstruct the row population and unit for this question. Resolve references from context. A displayed attribute value can name a new set of entities.")
VIEW='A is the output obtained by updating the previously displayed fields for this request. B independently derives exactly the output fields requested now. When both readings coincide they should agree.'
def prompt(arm,branch):
    if arm=='flat':return GEN+' Output A: a complete SQL answer and B: a second plausible complete SQL answer. They may coincide.'
    role=ROW[branch] if arm in ('full','row') else 'Identify a plausible row population for the latest request.'
    view=VIEW if arm in ('full','view') else 'A and B are two plausible output lists for this request. They may coincide.'
    return GEN+' '+role+' Output BASE: a complete valid SELECT query defining the needed joins, filters, grouping, ordering and a default answer. Output A: SELECT expressions and B: SELECT expressions. A and B replace only the outer SELECT list of BASE; use its table aliases, omit FROM and all later clauses. '+view

def call(arm,k,ddl,qs,prior,shown,did):
    user='Schema:\n'+ddl+'\nUser conversation:\n'+'\n'.join(f'{i+1}. {q}' for i,q in enumerate(qs))+f'\nPreviously submitted SQL: {shown}\nYour previous proposal: {prior}'
    body=dict(model='Qwen3-8B',messages=[dict(role='system',content=prompt(arm,k)),dict(role='user',content=user)],temperature=.35,top_p=.95,seed=1931+k,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False))
    key=g.digest(body);path=H/'requests'/(key+'.json');port=8017+int(did)%2
    with g.LOCKS[int(key[:5],16)%len(g.LOCKS)]:
        if not path.exists():
            for attempt in range(3):
                try:
                    res=requests.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body,timeout=150);res.raise_for_status();break
                except requests.RequestException:
                    if attempt==2:raise
                    time.sleep(2)
            reply=res.json();assert reply['model']==body['model']
            g.write(path,dict(body=body,text=reply['choices'][0]['message']['content'],finish=reply['choices'][0]['finish_reason'],usage=reply['usage']))
    return key,g.read(path)['text']

def work(ds,d,ddl):
    did,db=d['did'],d['db'];dst=H/'trajectories'/f'{ds}-{did}.json'
    if dst.exists():return
    path=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    first=d['first'];private={a:[first,first] for a in ARMS};shown={a:first for a in ARMS}
    out=[]
    for j,q in enumerate(d['qs']):
        event=dict(did=did,tid=j,db=db,q=q,arms={})
        for arm in ARMS:
            options=[];keys=[];fallback=[]
            if j:
                for k in range(2):
                    key,answer=call(arm,k,ddl,d['qs'][:j+1],private[arm][k],shown[arm],did);keys.append(key)
                    proposal,choices,backup=decode(answer,arm=='flat',path)
                    private[arm][k]=proposal;fallback.append(backup)
                    options.extend((2*k+s,sql) for s,sql in choices)
                rotation=(int(did)+j)%4
                shown[arm]=choose(options,path,rotation)
            else:options=[(0,first)]
            event['arms'][arm]=dict(chosen=shown[arm],candidates=options,requests=keys,fallback=fallback)
        out.append(event)
    g.write(dst,out)

if __name__=='__main__':
    for name in ('trajectories','requests'):(H/name).mkdir(exist_ok=True)
    previous={ds:g.read(E/'e466_candidate_design'/f'panel_mirror_{ds}.json') for ds in ('sparc','cosql')}
    used={r['db'] for vv in previous.values() for r in vv}
    for ds in ('cosql','sparc'):
        skip={r['did'] for r in previous[ds]};seen={'program_share','game_1','gymnast','music_2','loan_1'}
        arc=map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open());panel=[]
        for r in sorted(arc,key=lambda r:(r['db'] in used,g.digest(['e469',ds,r['did']]))):
            if r['db'] in seen or r['did'] in skip or len(r['turns'])<2:continue
            seq=[t['arms']['independent']['chains'][0] for t in r['turns']]
            panel.append(dict(did=r['did'],db=r['db'],qs=[t['question'] for t in seq],first=seq[0]['pred_sql'],outside=r['db'] not in used))
            seen.add(r['db'])
            if len(panel)==36:break
        g.write(H/f'panel_{ds}.json',panel);p=prompter(ds)
        ddl={d['db']:p._pm.get_db_prompt(p._args,d['db']) for d in panel}
        with ThreadPoolExecutor(30) as ex:list(ex.map(lambda d:work(ds,d,ddl[d['db']]),panel))
        print(ds,len(panel),flush=True)
