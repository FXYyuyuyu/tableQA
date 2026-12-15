from retrieve import *
from generate547 import ask,OpenAI,ThreadPoolExecutor
from state547 import hint
from threading import local
import time
tls=local()
original=g.native.SingleCall.chat
def intervene(self,messages,max_tokens=4000,**kwargs):
    old,new,control=tls.edit
    text=messages[-1]['content']
    assert text.count(demos(old))==1
    if control:
        m=messages[:-1]+[dict(messages[-1],content=text+'\n\n'+control['hint'])]
        kwargs.setdefault('think',self.cfg.think)
        size=len(self.tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs['think']))
        budget=min(max_tokens,16384-size-128)
        assert g.G.request_key(m,budget,dict(kwargs,endpoint=str(self.model.base_url)))==control['request'],control['request']
    messages=messages[:-1]+[dict(messages[-1],content=text.replace(demos(old),demos(new)))]
    return original(self,messages,max_tokens,**kwargs)
g.native.SingleCall.chat=intervene
ds=sys.argv[1];n=int(sys.argv[2])
common=g.read(BASE/f'short2_{ds}.json')
ref=g.read(BASE/f'calls3_{ds}.json')
plans=g.read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
audit=g.read(H/f'audit_{ds}.json')
prior=g.read((H/f'eval{n-1}' if n>1 else BASE/'eval0')/f'public_{ds}.json')
cache=g.read(H/f'calls{n-1}_{ds}.json') if n>1 else {}
questions={}
for r in g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json'):
    questions.setdefault(r['did'],[]).append(r['q'])
g.native.HERE=H
(H/'requests'/ds).mkdir(parents=True,exist_ok=True)
tok,cfg,prompt=g.setup(ds,'dev')
assert cfg.transition_k==4 and cfg.chainrw_rwdemos.endswith('bank_v2.jsonl')
clients=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=500) for port in (8017,8018)]
def work(k):
    did,t=k.split('.');t=int(t)
    qs=questions[did][:t+1];db=plans[did]['db']
    options=plans[did]['sites'][str(t)]['options']
    if __import__('hashlib').sha256(f'520/{ds}/{did}/{t}'.encode()).digest()[0]%2:options=options[::-1]
    obs=g.read(BASE/'observations'/ds/(k+'.json'))
    row={}
    for a in ('minimal','witness'):
        sql=prior[f'{did}.{t-1}'][a if n>1 else 'six']
        if n>1 and cache[k][a]['previous']==sql:
            row[a]=cache[k][a];continue
        old,new,axes=rank(qs,sql,options)
        assert old==audit[k]['new']
        control=common[k][a] if a=='minimal' else ref[k][a]
        if a=='minimal':
            header,body=control['hint'].rsplit('\n',1)
            msg=header+'\n'+json.dumps(dict(json.loads(body),previous_system_submission=sql),ensure_ascii=False)
        else:msg=hint(ds,db,sql,obs,a)
        tls.edit=(old,new,control)
        item=ask(did,t,db,qs,msg,clients,tok,cfg,prompt)
        item.update(previous=sql,original=old,selected=new,axes=axes,control_hash=control['request'])
        row[a]=item
    print('OK',k)
    return k,row
with ThreadPoolExecutor(17) as pool:out=dict(pool.map(work,common))
g.write(H/f'calls{n}_{ds}.json',out)
