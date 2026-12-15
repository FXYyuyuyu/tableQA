from generate547 import *
n=int(sys.argv[2]);ds=sys.argv[1]
prev=g.read(H/f'simple{n-1}'/f'public_{ds}.json') if n>1 else g.read(H/'eval0'/f'public_{ds}.json')
plans=g.read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
questions={}
for r in g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json'):questions.setdefault(r['did'],[]).append(r['q'])
tok,cfg,prompt=g.setup(ds,'dev')
g.native.HERE=H
clients=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=500) for p in (8017,8018)]
old=g.read(H/f'short{n-1}_{ds}.json') if n>1 else {}
def work(task):
    did,t,db,opts=task
    key=f'{did}.{t}'
    qs=questions[did][:t+1]
    message=g.message(ds,did,db,t,opts,set(),' '.join(qs),qs[-1])
    row={}
    for a in ('legacy','minimal'):
        prior=prev[f'{did}.{t-1}']['six' if n==1 else a] if a=='minimal' else None
        if n>1 and old[key][a]['previous']==prior:
            row[a]=old[key][a];continue
        if a=='minimal':
            head,payload=row['legacy']['hint'].rsplit('\n',1)
            message=head+'\n'+json.dumps(dict(json.loads(payload),previous_system_submission=prior),ensure_ascii=False)
        row[a]=ask(did,t,db,qs,message,clients,tok,cfg,prompt)
        row[a]['previous']=prior
    return key,row
tasks=[(did,int(t),r['db'],v['options']) for did,r in plans.items() for t,v in r['sites'].items() if v['size'][1]>=2]
with ThreadPoolExecutor(18) as ex:result=dict(ex.map(work,tasks))
g.write(H/f'short{n}_{ds}.json',result)
print('DONE',ds,n,len(result))
