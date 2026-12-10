"""Frozen e491 disagreement gate on the archived full dev seven-chain pools."""
from pathlib import Path
import os, sys, json, shutil, copy
from concurrent.futures import ThreadPoolExecutor
import httpx
H=Path(__file__).resolve().parent
X=H.parent
sys.path.insert(0,str(X/'e491_fact_allocation'))
from generate491 import request_arm, execute
sys.path.insert(0,str(X/'e396_dev_history'))
sys.argv[1:]=['sampling']
import evaluate as ev
ev.OUTPUT=H/'dev'
ev.ARMS=['direct']
os.environ.update(EXPERIMENT_OUT=str(ev.OUTPUT),EXPERIMENT_MODES='baseline,typed_select,direct')
def tables(rows,formal,ds,S,r4):
    from uncast import uncast
    proxy,core=copy.deepcopy(rows),copy.deepcopy(formal)
    folder=H/'dev'/ds
    folder.mkdir(exist_ok=True)
    jobs=[]
    for i,r in enumerate(rows):
        if r['tid']==0:questions=[]
        questions.append(r['q'])
        groups={}
        for c in r['cands']:
            status,sig,_=execute(ds,r['db'],c['sql'])
            if sig is not None:groups.setdefault(sig,[status,0])[1]+=1
        g=sorted(groups.values(),key=lambda x:-x[1])
        if r['tid'] and g and (g[0][0]=='empty' or (len(g)>1 and g[1][1]>=2 and g[0][1]-g[1][1]<=1)):
            jobs.append((i,dict(did=r['did'],db=r['db'],questions=questions.copy())))
    with httpx.Client(timeout=180,trust_env=False) as client, ThreadPoolExecutor(24) as pool:
        def gen(job):
            i,r=job
            f=request_arm(client,ds,folder,{},r,'direct')[2]
            return i,json.loads((folder/f).read_text())['sql']
        for i,raw in pool.map(gen,jobs):
            db=rows[i]['db']
            _,(p,hit)=S._prep_one((raw,db))
            repaired=S.rep(raw,db)
            proxy[i]['cands'].append(dict(raw=raw,sql=p,r4=hit,slot=7))
            core[i]['cands'].append(dict(raw=repaired,sql=uncast(r4.get((repaired,db),repaired)),r4=(repaired,db) in r4,slot=7))
    (H/f'dev_triggers_{ds}.json').write_text(json.dumps([i for i,r in jobs]))
    return dict(typed_select=(rows,formal),direct=(proxy,core))
original_record=ev.record_results
def record(report,data,work):
    for ds,d in data.items():
        (H/'dev'/f'final_{ds}.json').write_text(json.dumps({m:d['final'][m] for m in ('typed_select','direct')}))
    original_record(report,data,work)
ev.record_results=record
ev.build_tables=tables
if __name__=='__main__':
    if not (ev.OUTPUT/'work_cache.pkl').exists():shutil.copy2(X/'e396_dev_history/sampling/work_cache.pkl',ev.OUTPUT/'work_cache.pkl')
    ev.run()
