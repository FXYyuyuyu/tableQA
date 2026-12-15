import sys
from pair import HERE, OLD, retrieve
from retrieve import g, demos, lexical, BASE, E
H = HERE
from generate547 import ask,OpenAI,ThreadPoolExecutor
from threading import local
tls=local()
original=g.native.SingleCall.chat
def intervene(self,messages,max_tokens=4000,**kwargs):
    old,new,qs,sql=tls.edit
    text=messages[-1]['content']
    assert text.count(demos(old))==1
    pre,mark,_=text.rpartition('User dialogue before this turn:\n')
    assert mark
    text=pre.replace(demos(old),demos(new))
    if len(qs)>2:text+='Earlier user questions:\n'+'\n'.join(qs[:-2])+'\n'
    text+=f'Previous question: {qs[-2]}\nPrevious SQL: {sql}\n\nCurrent question: {qs[-1]}'
    return original(self,messages[:-1]+[dict(messages[-1],content=text)],max_tokens,**kwargs)
g.native.SingleCall.chat=intervene
ds=sys.argv[1];n=int(sys.argv[2])
common=g.read(BASE/f'short2_{ds}.json')
plans=g.read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
prior=g.read((H/f'eval{n-1}' if n>1 else OLD/'eval3')/f'public_{ds}.json')
cache=g.read(H/f'calls{n-1}_{ds}.json') if n>1 else g.read(OLD/f'calls3_{ds}.json')
statuses = g.read(H/'bank.json')
questions={}
for r in g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json'):
    questions.setdefault(r['did'],[]).append(r['q'])
g.native.HERE=H
(H/'requests'/ds).mkdir(parents=True,exist_ok=True)
tok,cfg,prompt=g.setup(ds,'dev')
clients=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=500, max_retries=1) for port in (8017,8018)]
def work(k):
    did,t=k.split('.');t=int(t)
    qs=questions[did][:t+1];db=plans[did]['db']
    options=plans[did]['sites'][str(t)]['options']
    prevkey=f'{did}.{t-1}'
    old=lexical(' '.join(qs))[:4]
    sql = prior[prevkey]['witness']
    ranking = retrieve(qs, sql, options, statuses)
    new = ranking['selected']
    last = cache[k]['witness']
    msg = common[k]['legacy']['hint']
    assert msg == last['hint']
    if sql == last['previous'] and new == last['selected']:
        return k, {'witness': last}
    tls.edit = (old, new, qs, sql)
    item = ask(did, t, db, qs, msg, clients, tok, cfg, prompt)
    item.update(previous=sql, original=old, selected=new, ranking=ranking)
    print('generated', k)
    return k, {'witness': item}
with ThreadPoolExecutor(17) as pool:out=dict(pool.map(work,common))
g.write(H/f'calls{n}_{ds}.json',out)
