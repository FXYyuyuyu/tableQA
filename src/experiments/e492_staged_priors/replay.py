from pathlib import Path
import json,pickle,sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from priors import H,ROOT,read,write,projection
X=H.parent
ARGS=sys.argv[1:].copy()
sys.path.insert(0,str(next(X.glob('e491_*'))))
from score491 import prepare,ARCHIVE,frozen_system,score_job,execute,snapshots,chains,sqls
from selection import V,submit

def run(ds,mode):
    old=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system()
    meta=read(next(X.glob('e383*/pool_'+ds+'_scoped_values.json')))
    stage=read(next(X.glob('e467*/policy_train_'+ds+'.json')))
    prior=read(H/f'pred_{ds}.json') if mode=='prior' else {}
    archive=read(next(X.glob('e491*/paired_'+ds+'.json')))
    manifest=read(next(X.glob('e491*/outputs_'+ds+'.json')))
    raw_by={d['did']:[sqls(chains(t)) for t in d['turns']] for d in snapshots(ds)}
    rows=[]; triggered=[];ledger={};charged=0
    for i,(r,a,p) in enumerate(zip(meta,archive,stage)):
        did,tid,db=r['did'],r['tid'],r['db']
        assert all((z['did'],z['tid'],z['db'])==(did,tid,db) for z in (a,p))
        raw=raw_by[did][tid]
        slots=sorted([1,2,4,5,6]+[0,3][:p['visible']-5]) if mode.startswith('stage') else list(range(7))
        if mode=='strict':
            core=[1,2,4,5,6]
            fixed={old[ds,raw[k],r['gold'],db]['value']['sql'] for k in core}
            if len(fixed)==1 and execute(ds,db,next(iter(fixed)))[0]=='ok':
                slots=core;triggered.append(i)
            for k in slots:
                charged+=tid-ledger.get((did,k),-1);ledger[did,k]=tid
        cs=[];groups=defaultdict(list);status={}
        def add(k,s,v):
            for key,res in v['executions'].items():system._E[db,key]=res
            cs.append(dict(slot=k,sql=v['sql'],raw=s,r4=v['r4']))
        for k in slots:
            s=raw[k];v=old[ds,s,r['gold'],db]['value'];add(k,s,v)
            st,sig,_=execute(ds,db,v['sql'])
            if sig is not None:groups[sig].append(cs[-1]);status[sig]=st
        gs=sorted(groups,key=lambda g:-len(groups[g]))
        weak=tid and gs and (status[gs[0]]=='empty' or (len(gs)>1 and len(groups[gs[1]])>=2 and len(groups[gs[0]])-len(groups[gs[1]])<=1))
        if mode.startswith('stage') and weak:
            arm={'stage':'direct','stage_facts':'facts','stage_public':'public'}[mode]
            f=manifest[f'{did}/{tid}'][arm]
            s=read(next(X.glob('e491*/requests/'+ds+'/'+f)))['sql']
            add(7,s,prepare((ds,db,s))[1]['value']);triggered.append(i)
        if mode=='prior' and weak and len(gs)>1:
            label,conf=prior[str(i)]
            choices=[[c for c in groups[g] if projection(c['sql'])==label] for g in gs[:2]]
            if conf>=4 and bool(choices[0])!=bool(choices[1]):
                pick=(choices[0] or choices[1])[0]
                cs.append(dict(pick,slot=7));triggered.append(i)
        rows.append(dict(r,cands=cs))
    system.set_ctx(rows);selector=V.C.Selector(system);out=[];jobs=set()
    for i,(r,a,p) in enumerate(zip(rows,archive,stage)):
        if not r['tid']:state=None
        selector.index=i
        candidate=selector.choose(r)
        db=r['db']
        chosen,state,_=submit(r['q'],candidate['sql'],ROOT/'data'/ds/'database'/db/(db+'.sqlite'),state)
        key=('train',ds,db,chosen,r['gold'])
        if chosen!=a['chosen']['archive']:jobs.add(key)
        out.append(dict(did=r['did'],tid=r['tid'],sql=chosen,base=a['ts']['archive'],trigger=i in triggered))
    with ProcessPoolExecutor(6) as pool:labels={k:v['ts'] for k,v in pool.map(score_job,jobs)}
    for r,a,o in zip(rows,archive,out):
        o['ts']=labels.get(('train',ds,r['db'],o['sql'],r['gold']),o['base'])
    write(H/f'{mode}_{ds}.json',out)
    if mode=='strict':write(H/f'strict_cost_{ds}.json',charged)
if __name__=='__main__':run(*ARGS[:2])
