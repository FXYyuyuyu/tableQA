import sys
ARGS=sys.argv[1:]
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import time

import httpx

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e490_semantic_allocation'))
from generate490 import request_arm,read,write,waves,digest,execute
from common479 import mirror

CATS=('source','filters','projection','order')
MAIN=('direct','public','facts')


def plan(ds,complete=False):
    core=read(EXPS/'e490_semantic_allocation'/f'plan_{ds}.json')['core']
    rows=[]; previous={}
    for x in mirror(ds):
        did,tid,db=x['did'],x['tid'],x['db']
        prior,questions,parts=previous.get(did,(None,[],[]))
        questions=[*questions,x['q']]
        ranked={}
        for s in x['sqls']:
            status,sig,_=execute(ds,db,s)
            if sig is not None:
                ranked.setdefault(sig,[status,0])[1]+=1
        groups=sorted(ranked.values(),key=lambda g:-g[1])
        gate=bool(tid and groups and (groups[0][0]=='empty' or
            (len(groups)>1 and groups[1][1]>=2 and groups[0][1]-groups[1][1]<=1)))
        r=dict(did=did,tid=tid,db=db,questions=questions,public=prior,gate=gate)
        if tid:
            r['facts']={k:v for k,v in waves.packet(ds,db,prior).items() if k!='sql'}
        if gate:r['donors']=parts
        rows.append(r)
        previous[did]=(x['selected'],questions,[x['sqls'][j] for j in core])
    panel=sorted([r for r in rows if r['gate']],key=lambda r:digest(f"491/{ds}/{r['did']}/{r['tid']}"))[:96]
    design={id(r) for r in panel}
    for r in rows:r['initial_panel']=id(r) in design
    if complete:panel=[r for r in rows if r['gate']]
    for r in panel:
        r['components']={}
        for cat in CATS:
            c=Counter(json.dumps(val) for sql in r['donors'] for val in [waves.structure(sql).get(cat)] if val)
            r['components'][cat]=dict(consensus=[json.loads(k) for k,v in c.items() if v>=3],
                                      alternatives=[json.loads(k) for k,v in c.items() if v<3])
    root=HERE/'expanded' if complete else HERE
    root.mkdir(exist_ok=True)
    write(root/f'plan_{ds}.json',rows)
    return rows


def generate(ds,complete=False):
    rows=plan(ds,complete)
    folder=HERE/'requests'/ds
    folder.mkdir(parents=True,exist_ok=True)
    for path in (EXPS/'e490_semantic_allocation'/'requests'/ds).glob('*.json'):
        if not (folder/path.name).exists():os.link(path,folder/path.name)
    jobs=[]
    for r in rows:
        names=list(MAIN if r['tid'] else ['direct'])
        if 'components' in r:names+=list(CATS)+['own_'+c for c in CATS]
        jobs.extend((r,n) for n in names)
    def work(item):
        r,n=item
        name=n
        if n not in MAIN:
            cat=n.removeprefix('own_')
            val=waves.structure(r['public']).get(cat)
            own=dict(consensus=[val] if val else [],alternatives=[])
            r=dict(r,components={cat:own if n.startswith('own_') else r['components'][cat]})
            name='components'
        for attempt in range(4):
            try:
                _,_,key=request_arm(client,ds,folder,{},r,name)
                return r['did'],r['tid'],n,key
            except (httpx.TransportError,httpx.HTTPStatusError):
                if attempt==3:raise
                time.sleep(2**attempt)
    # Interleave dialogues across devices and avoid a long single-port tail.
    jobs.sort(key=lambda item:digest(str((ds,item[0]['did'],item[0]['tid'],item[1]))))
    mapping={}
    with httpx.Client(timeout=600,trust_env=False) as client,ThreadPoolExecutor(72) as pool:
        for i,(did,tid,name,key) in enumerate(pool.map(work,jobs),1):
            mapping.setdefault(f'{did}/{tid}',{})[name]=key
            if i%500==0:print(ds,i,len(jobs),flush=True)
    root=HERE/'expanded' if complete else HERE
    write(root/f'outputs_{ds}.json',mapping)
    print('done',ds,len(rows),len(jobs),flush=True)


if __name__=='__main__':generate(ARGS[0],'--expanded' in ARGS)
