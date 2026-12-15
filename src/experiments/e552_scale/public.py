"""Rebuild e548b calls. Strict cache-only replay for 8B and model-specific inference for 4B/14B."""
from pathlib import Path
import sys
import threading
H=Path(__file__).resolve().parent
E=H.parent
OLD=E/'e548b_public_context'
sys.path.insert(0,str(OLD))
from retrieve import g,demos,lexical,shape,pattern,features,jac,bank,_toks
from generate547 import ask,OpenAI,ThreadPoolExecutor

size,ds,step=sys.argv[1:4]
step=int(step)
model=f'Qwen3-{size}B'
tls=threading.local()
folder=(OLD/'requests'/ds if size=='8' else H/'requests'/model/ds)
folder.mkdir(exist_ok=True,parents=True)
def chat(self,messages,max_tokens=4000,**kwargs):
    old,new,qs,sql=tls.edit
    prefix,mark,_=messages[-1]['content'].rpartition('User dialogue before this turn:\n')
    assert mark and prefix.count(demos(old))==1
    text=prefix.replace(demos(old),demos(new))
    if len(qs)>2:
        text+='Earlier user questions:\n'+'\n'.join(qs[:-2])+'\n'
    text+=f'Previous question: {qs[-2]}\nPrevious SQL: {sql}\n\nCurrent question: {qs[-1]}'
    messages=[*messages[:-1],dict(messages[-1],content=text+'\n\n'+self.hint)]
    kwargs.setdefault('think',self.cfg.think)
    length=len(self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs['think']))
    budget=min(max_tokens,16384-length-128)
    assert budget>0 and self.key is None
    self.key=g.G.request_key(messages,budget,dict(kwargs,endpoint=str(self.model.base_url)))
    path=folder/(self.key+'.json')
    if size=='8':
        assert self.key==tls.expected and path.exists(),(tls.expected,self.key)
    if not path.exists():
        result=self.model.chat.completions.create(model=model,messages=messages,temperature=0,top_p=1,max_tokens=budget,extra_body={'chat_template_kwargs':{'enable_thinking':kwargs['think']}})
        assert result.model==model
        choice=result.choices[0]
        g.write(path,dict(model=model,request=self.key,text=choice.message.content or ' ',usage=result.usage.model_dump(),finish=choice.finish_reason))
    record=g.read(path)
    assert record.get('model',model)==model and record['usage']['prompt_tokens']>0
    return record['text']

def examples(qs,previous,options):
    anchors=sorted(_toks(' '.join(qs[:-2]))&_toks(previous.replace('_',' ')))
    q=' '.join([*anchors,*qs[-2:]])
    order=lexical(q)
    p=shape(previous)
    x,y=map(shape,options)
    axes=sorted(k for k in x.keys()&y.keys() if x[k]!=y[k])
    selected=order[:4]
    if axes:
        targets=[pattern(p,c,axes) for c in (x,y)]
        def score(i):
            before,after,w=features(i)
            transition=pattern(before,after,axes)
            return .5*jac(_toks(q),bank[i]['_t'])+.3*jac(_toks(qs[-1]),w)+.2*max(jac(transition,z) for z in targets)
        selected[-1]=max(order[3:32],key=score)
    return selected

g.native.SingleCall.chat=chat
if size=='8':
    ref=g.read(OLD/f'calls3_{ds}.json')
    plan=g.read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
    sites={f'{d}.{t}':dict(db=row['db'],options=v['options']) for d,row in plan.items() for t,v in row['sites'].items() if v['size'][1]>=2}
    assert sites.keys()==ref.keys()
    prior=g.read(OLD/'eval3'/f'public_{ds}.json')
    arm='witness'
else:
    sites=g.read(H/f'sites_{size}_{ds}.json')
    directory=H/'qall_0' if step==1 else H/f'q{size}_{step-1}'
    arm=('six' if step==1 else 'pub')+size
    prior={f"{r['did']}.{r['tid']}":r['sql'] for r in g.read(directory/f'paired_dev_{ds}.json')}
cache=g.read(H/f'calls_{size}_{step-1}_{ds}.json') if step>1 else {}
questions={}
for r in g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json'):
    questions.setdefault(r['did'],[]).append(r['q'])
tok,cfg,prompt=g.setup(ds,'dev')
if size!='8':
    cfg.model=model
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-'+size+'b',local_files_only=True)
    prompt=g.G.make_prompter(cfg)
ports=(8017,8017) if size=='14' else (8017,8018)
clients=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=900,max_retries=1) for port in ports]
if size!='8':
    assert all(c.models.list().data[0].id==model for c in clients)
def evidence(k):
    did,t=k.split(".")
    t=int(t)
    qs=questions[did][:t+1]
    return g.message(ds,did,sites[k]["db"],t,sites[k]["options"],set()," ".join(qs),qs[-1])
hints={k:cache[k]['witness']['hint'] if k in cache else evidence(k) for k in sites}
for k,hint in hints.items():
    import json
    cards=json.loads(hint.split('\n',1)[1])['competing_interpretations']
    if not all(c['observed']['rows'] for c in cards):
        hints[k]=evidence(k)
        cards=json.loads(hints[k].split('\n',1)[1])['competing_interpretations']
        assert all(c['observed']['rows'] for c in cards), k
def work(k):
    did,t=k.split('.')
    t=int(t)
    sql=prior[f'{did}.{t-1}'][arm]
    if k in cache and cache[k]['witness']['previous']==sql:
        return k,cache[k]
    db=sites[k]['db']
    qs=questions[did][:t+1]
    options=sites[k]['options']
    old=lexical(' '.join(qs))[:4]
    new=examples(qs,sql,options)
    hint=hints[k]
    tls.edit=(old,new,qs,sql)
    if size=='8':
        expected=ref[k]['witness']
        for field,value in [('original',old),('selected',new),('previous',sql),('hint',hint)]:
            assert expected[field]==value,(k,field,value)
        tls.expected=expected['request']
    item=ask(did,t,db,qs,hint,clients,tok,cfg,prompt)
    item.update(previous=sql,selected=new,model=model)
    if size=='8':
        for field in ('previous','selected','hint','request','response','sql'):
            assert item[field]==ref[k]['witness'][field],(k,field)
    print('complete',k,flush=True)
    return k,{'witness':item}
with ThreadPoolExecutor(16) as pool:
    results=dict(pool.map(work,sites))
g.write(H/f'calls_{size}_{step}_{ds}.json',results)
