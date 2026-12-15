from retrieve import *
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
prior=g.read((H/f'eval{n-1}' if n>1 else BASE/'eval0')/f'public_{ds}.json')
cache=g.read(H/f'calls{n-1}_{ds}.json') if n>1 else {}
questions={}
for r in g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json'):
    questions.setdefault(r['did'],[]).append(r['q'])
g.native.HERE=H
(H/'requests'/ds).mkdir(parents=True,exist_ok=True)
tok,cfg,prompt=g.setup(ds,'dev')
clients=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=500) for port in (8017,8018)]
def work(k):
    did,t=k.split('.');t=int(t)
    qs=questions[did][:t+1];db=plans[did]['db']
    options=plans[did]['sites'][str(t)]['options']
    prevkey=f'{did}.{t-1}'
    old=lexical(' '.join(qs))[:4]
    row={}
    for a in ('minimal','witness'):
        sql=prior[prevkey][a if n>1 else 'six']
        if n>1 and cache[k][a]['previous']==sql:
            row[a]=cache[k][a];continue
        # Only historical words grounded in the previous submission survive beyond the last question.
        anchored=sorted(_words(' '.join(qs[:-2]))&_words(sql.replace('_',' ')))
        q=' '.join([*anchored,*qs[-2:]])
        order=lexical(q)
        new=old.copy()
        p=shape(sql);x,y=map(shape,options)
        axes=sorted(j for j in x.keys()&y.keys() if x[j]!=y[j])
        if a=='witness':
            new=order[:4]
            if axes:
                targets=[pattern(p,c,axes) for c in (x,y)]
                def score(i):
                    before,after,w=features(i)
                    r=pattern(before,after,axes)
                    return .5*jac(_words(q),bank[i]['_t'])+.3*jac(_words(qs[-1]),w)+.2*max(jac(r,z)for z in targets)
                new[-1]=max((i for i in order[:32] if i not in new[:3]),key=score)
        msg=common[k]['legacy']['hint']
        tls.edit=(old,new,qs,sql)
        item=ask(did,t,db,qs,msg,clients,tok,cfg,prompt)
        item.update(previous=sql,original=old,selected=new,axes=axes,anchors=anchored)
        row[a]=item
    print('OK',k)
    return k,row
from mtsql.gen.paradigms import _toks as _words
with ThreadPoolExecutor(17) as pool:out=dict(pool.map(work,common))
g.write(H/f'calls{n}_{ds}.json',out)
