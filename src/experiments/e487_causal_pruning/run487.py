"""Route an arriving question on six visible slots and roll forward affected private histories."""
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
from common482 import chains, execute, groups, read, snapshots, sqls, write
from terminal479 import CORE, RECEIVERS, hints


def receiver(ds,did,tid):
    return RECEIVERS[1-sha256(f'e479/{ds}/{did}/{tid}'.encode()).digest()[0]%2]


def gate(ds,db,six,k):
    assert six[k] is None
    five=groups(ds,db,six,CORE)
    if len(five)<2 or len(five[0])>3 or any(execute(ds,db,six[g[0]])[0]!='ok' for g in five[:2]):
        return None
    ranked=groups(ds,db,six,[j for j in range(7) if j!=k])
    if len(ranked)<2 or len(ranked[1])<2 or len(ranked[0])-len(ranked[1])>1:
        return None
    if any(execute(ds,db,six[g[0]])[0]!='ok' for g in ranked[:2]):
        return None
    target=five[1][0]
    if target in ranked[1]:
        opposition=ranked[0]
    elif len(ranked[0])==len(ranked[1]) and target in ranked[0]:
        opposition=ranked[1]
    else:
        return None
    return dict(receiver=k,source=target,opposition=opposition,choices=[six[g[0]] for g in five[:2]])


def first_gate(ds,d):
    for tid,t in enumerate(d['turns']):
        if tid:
            k=receiver(ds,d['did'],tid)
            six=sqls(chains(t))
            six[k]=None
            if gate(ds,d['db'],six,k):
                return tid
    return None


def prepare(ds):
    plan={d['did']:first_gate(ds,d) for d in snapshots(ds)}
    write(HERE/f'plan_{ds}.json',plan)
    print(ds,'dialogs',len(plan),'activated',sum(v is not None for v in plan.values()),flush=True)


def generate(ds):
    from openai import OpenAI
    from empty482 import G, commit, configure, native, setup_slots
    from dataclasses import asdict
    # Use the exact native cache key. Historical caches were generated with identical options.
    archives=[d/'requests'/ds for d in HERE.parent.glob('e4*') if d!=HERE]
    archives.extend(HERE.parent/'e485_shared_conditions'/'requests'/r/ds for r in ('1','2'))
    class Client(native.SingleCall):
        def chat(self,messages,max_tokens=4000,**kwargs):
            if self.hint:
                messages=[*messages[:-1],dict(messages[-1],content=messages[-1]['content']+'\n\n'+self.hint)]
            kwargs.setdefault('think',self.cfg.think)
            length=len(self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs['think']))
            budget=min(max_tokens,16384-length-128)
            assert self.key is None and budget>0
            self.key=G.request_key(messages,budget,dict(kwargs,endpoint=str(self.model.base_url)))
            fname=self.key+'.json'
            target=HERE/'requests'/ds/fname
            with native.LOCKS[int(self.key[:6],16)%len(native.LOCKS)]:
                for folder in [target.parent,*archives]:
                    path=folder/fname
                    if path.exists():
                        saved=read(path)
                        if 'text' in saved:
                            self.origin=str(path.relative_to(HERE.parent))
                            return saved['text']
                reply=self.model.chat.completions.create(model='Qwen3-8B',messages=messages,temperature=0,top_p=1,
                          max_tokens=budget,extra_body={'chat_template_kwargs':{'enable_thinking':kwargs['think']}})
                assert reply.model=='Qwen3-8B'
                choice=reply.choices[0]
                text=choice.message.content or ' '
                native.dump(target,dict(text=text,usage=reply.usage.model_dump(),finish=choice.finish_reason))
                self.origin=str(target.relative_to(HERE.parent))
                return text

    plan=read(HERE/f'plan_{ds}.json')
    out=HERE/'dialogs'
    out.mkdir(exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    tok,cfgs,prompts=setup_slots(ds,RECEIVERS)
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=2,timeout=600) for p in (8017,8018)]
    def work(d):
        did,db=d['did'],d['db']
        dest=out/f'{ds}-{did}.json'
        if dest.exists():
            return
        start=plan[did]
        traces=[chains(t) for t in d['turns']]
        arms=('control','shared')
        histories={a:{k:[commit(t[k]) for t in traces[:start]] for k in RECEIVERS} for a in arms}
        active={a:set() for a in arms}
        turns=[]
        for tid in range(start,len(traces)):
            k=receiver(ds,did,tid)
            other=6-k
            dialog=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in traces[:tid+1]])
            turn={}
            for a in arms:
                pool=sqls(traces[tid])
                calls={}
                def step(j,run,hint=''):
                    history=histories[a][j]
                    if run:
                        cfg=cfgs[j]
                        state=G.DialogueState(dialog_id=did,db_id=db,commits=list(history))
                        client=Client(models[(int(did)+j)%2],tok,cfg,hint,ds)
                        configure(cfg,db)
                        G._run_turn(cfg,client,prompts[j],state,int(did),dialog,tid)
                        assert len(state.commits)==tid+1 and client.key
                        history.append(state.commits[-1])
                        calls[j]=dict(key=client.key,path=client.origin)
                        pool[j]=history[-1].pred_sql
                        active[a].add(j)
                    else:
                        history.append(commit(traces[tid][j]))
                step(other,other in active[a])
                six=pool.copy()
                six[k]=None
                g=gate(ds,db,six,k)
                hint=hints(ds,did,db,tid,g['choices'],'conditions')[RECEIVERS.index(k)] if a=='shared' and g else ''
                step(k,bool(g) or k in active[a],hint)
                turn[a]=dict(sqls=pool,gate=g,requests=calls)
            assert tid!=start or all(turn[a]['gate'] for a in arms)
            turns.append(dict(tid=tid,arms=turn))
        write(dest,dict(did=did,db=db,turns=turns))
        print('done',ds,did,flush=True)
    try:
        with ThreadPoolExecutor(18) as pool:
            list(pool.map(work,(d for d in snapshots(ds) if plan[d['did']] is not None)))
    finally:
        for client in models:
            client.close()


if __name__=='__main__':
    ds=sys.argv[1]
    prepare(ds)
    generate(ds)
