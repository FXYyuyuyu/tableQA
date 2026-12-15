"""Causal row reuse only on exact input identity. Guard state follows the composed path."""
from generate547 import *
from state547 import hint
sys.path.insert(0,str(E/'e422_observed_exclusion'))
from guard import submit
n=int((H/'verified').read_text())
step=int(sys.argv[1])

for ds in ('sparc','cosql'):
    folder=H/f'eval{n}'
    pre={a:(folder/f'pred_{ds}_{a}.sql').read_text().strip('\n').replace('\n\n','\n').splitlines() for a in ['delta','witness','question','six']}
    rows=g.read(folder/f'paired_dev_{ds}.json')
    calls=g.read(H/f'calls{n}_{ds}.json')
    source=g.read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    for a in pre:assert len(pre[a])==len(rows)
    chosen={k:{} for k in calls}
    prevs=g.read(H/f'gate{step-1}'/f'public_{ds}.json') if step>1 else None
    tok,cfg,prompt=g.setup(ds,'dev')
    g.native.HERE=H
    clients=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=500) for port in (8017,8018)]
    for mode in ['delta','witness']:
        path=[]
        for i,r in enumerate(rows):
            t=r['tid'];db=r['db'];k=f"{r['did']}.{t}"
            if t==0:state=None;prev=''
            a='six'
            if k in calls:
                evidence=g.read(H/'observations'/ds/(k+'.json'))
                if prevs:prev=prevs[f"{r['did']}.{t-1}"][mode]
                message=hint(ds,db,prev,evidence,mode)
                a='question' if '"comparison":"unresolved"' in message else mode
                item=calls[k][a]
                if a==mode and message!=item['hint']:
                    qs=[z['q'] for z in source[i-t:i+1]]
                    item=ask(r['did'],t,db,qs,message,clients,tok,cfg,prompt)
                    item['previous']=prev
                chosen[k][mode]=item
            sql,state,_=submit(source[i]['q'],pre[a][i],g.ROOT/'data'/ds/'database'/db/(db+'.sqlite'),state)
            prev=sql
    g.write(H/f'conditional{step}_{ds}.json',chosen)
