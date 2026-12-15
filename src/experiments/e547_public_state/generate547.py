import sys,json,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e520_fixed_receiver'))
import generate520 as g
from state547 import build

def ask(did,t,db,qs,message,clients,tok,cfg,prompt):
    conv=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in qs])
    class Client(g.native.SingleCall):
        def chat(self,messages,*args,**kw):
            if not t:return super().chat(messages,*args,**kw)
            header,mark,rest=messages[0]['content'].partition('Step 1 - rewrite')
            assert mark and 'earlier conversation' in header
            system='You answer conversational database questions. You receive the original user dialogue, the current question and possibly fallible evidence. Use the current request as the primary instruction.\n'+mark+rest
            messages=[dict(messages[0],content=system),*messages[1:]]
            text=messages[-1]['content']
            pre,sep,tail=text.rpartition('Previous questions as asked (the earlier rewrite and SQL are not shown because they may be wrong): ')
            assert sep
            text=pre+'User dialogue before this turn:\n'+'\n'.join(f'{i+1}. {q}' for i,q in enumerate(qs[:-1]))+'\n\nCurrent question: '+qs[-1]
            return super().chat(messages[:-1]+[dict(messages[-1],content=text)],*args,**kw)
    state=g.G.DialogueState(dialog_id=did,db_id=db)
    for i,q in enumerate(qs[:-1]):state.commit(i,q,'','')
    c=Client(clients[(int(did)+t)%2],tok,cfg,message,cfg.dataset)
    g.configure(cfg,db)
    start=time.monotonic()
    trace=g.G._run_turn(cfg,c,prompt,state,int(did),conv,t,independent=True)
    assert c.key and len(state.commits)==t+1
    return dict(sql=trace['pred_sql'],response=trace['response'],request=c.key,previous=None,hint=message,seconds=time.monotonic()-start)

def run(ds,n):
    root=E/'e546_public_p7'
    plan=g.read(root/f'plan_dev_{ds}.json')
    prev=g.read(H/f'eval{n-1}'/f'public_{ds}.json')
    questions={}
    for r in g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json'):
        questions.setdefault(r['did'],[]).append(r['q'])
    g.native.HERE=H
    (H/'requests'/ds).mkdir(parents=True,exist_ok=True)
    tok,cfg,prompt=g.setup(ds,'dev')
    clients=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=500) for p in (8017,8018)]
    folder=H/'observations'/ds
    folder.mkdir(parents=True,exist_ok=True)
    arms=['question','public','flat','delta','witness']
    old=g.read(H/f'calls{n-1}_{ds}.json') if n>1 else {}
    def work(task):
        did,t,db,opts=task
        key=f'{did}.{t}'
        qs=questions[did][:t+1]
        if hashlib.sha256(f'520/{ds}/{did}/{t}'.encode()).digest()[0]%2:opts=opts[::-1]
        obs=folder/(key+'.json')
        if not obs.exists():g.write(obs,build(ds,db,opts,g))
        evidence=g.read(obs)
        row={}
        for a in arms+(['wide_witness'] if n>1 else []):
            if a=='wide_witness' and prev[f'{did}.{t-1}'][a]==row['witness']['previous']:
                row[a]=row['witness']
                continue
            sql=prev[f'{did}.{t-1}']['six' if n==1 else a] if a!='question' else None
            if n>1 and a in old[key] and sql==old[key][a]['previous']:
                row[a]=old[key][a];continue
            from state547 import hint
            message=hint(ds,db,sql,evidence,a.removeprefix("wide_"))
            row[a]=ask(did,t,db,qs,message,clients,tok,cfg,prompt)
            row[a]['previous']=sql
        return key,row
    tasks=[(did,int(t),r['db'],v['options']) for did,r in plan.items() for t,v in r['sites'].items() if v['size'][1]>=2]
    assert len(tasks)=={'sparc':96,'cosql':54}[ds]
    with ThreadPoolExecutor(15) as pool:result=dict(pool.map(work,tasks))
    g.write(H/f'calls{n}_{ds}.json',result)
    print('DONE',ds,n,len(result),sum(v!=old.get(k) for k,v in result.items()))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
