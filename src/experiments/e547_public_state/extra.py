from generate547 import *
from common479 import groups
def extra(ds):
    rows=g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    questions={};tasks=[];strong=set()
    for r in rows:
        did,t,db=r['did'],r['tid'],r['db']
        questions.setdefault(did,[]).append(r['q'])
        if r['q'].strip()=='* I have left the chat *':continue
        pool=[c['sql'] for c in r['cands'][:6]]
        top=groups(ds,db,pool,range(6))[:2]
        if len(top)<2 or len(top[0])-len(top[1])>1:continue
        if t and len(top[1])>=2 and all(g.execute(ds,db,pool[z[0]])[0]=='ok' for z in top):
            strong.add(f'{did}.{t}')
        else:tasks.append((did,t,db))
    ref=g.read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
    assert strong=={f'{did}.{t}' for did,r in ref.items() for t,v in r['sites'].items() if v['size'][1]>=2}
    print(ds,len(tasks),len(strong))
    g.native.HERE=H
    tok,cfg,prompt=g.setup(ds,'dev')
    clients=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=500) for p in (8017,8018)]
    def work(task):
        did,t,db=task
        qs=questions[did][:t+1]
        key=f'{did}.{t}'
        item=ask(did,t,db,qs,'',clients,tok,cfg,prompt)
        item['previous']=None
        return key,item
    with ThreadPoolExecutor(6) as pool:result=dict(pool.map(work,tasks))
    g.write(H/f'extra_{ds}.json',result)
if __name__=='__main__':extra(sys.argv[1])
