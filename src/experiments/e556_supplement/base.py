from devrows import *
import sys
sys.path.insert(0,str(E/'e475_five_row_ablation'))
from replay_ablation import normalize,text_vote,apply_exclusion,official_evaluator
from concurrent.futures import ProcessPoolExecutor
def label(a):
    ds,db,s,g=a
    return official_evaluator()('dev',ds,db,s,g)['ts']
for ds in ['sparc','cosql']:
    rows=[];todo={}
    for x,y,z in data(ds):
        d,t,db,q=(z[k] for k in ['did','tid','db','q'])
        if not t:
            a=read(E/'e474_e422_backbones/llama_sc7'/ds/(d+'-0.json'));state=None
        assert a[t]['question']==q
        raw=a[t]['pred_sql'] or 'SELECT *'
        s=normalize(raw,q,db) if q.strip()!='* I have left the chat *' else 'SELECT *'
        s,state,_=apply_exclusion(q,s,path(ds,db),state)
        rows.append(dict(did=d,tid=t,db=db,sql=s,raw=raw))
        for v in (s,raw):todo[db,v,z['gold']]=None
    with ProcessPoolExecutor(6) as pool:
        result=dict(zip(todo,pool.map(label,[(ds,*k) for k in todo])))
    for r,(_,_,z) in zip(rows,data(ds)):
        r.update(ts=result[r['db'],r['sql'],z['gold']],cov=result[r['db'],r['raw'],z['gold']])
    (H/f'base_llama_{ds}.json').write_text(json.dumps(rows))
    print(ds,sum(r['ts'] for r in rows))
