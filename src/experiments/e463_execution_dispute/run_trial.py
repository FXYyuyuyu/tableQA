from collections import defaultdict
import json
from pathlib import Path
import pickle
import sys
from sklearn.linear_model import LogisticRegression

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e451_disputed_clusters'))
from dispute import R, option, fold

def prepare(ds, system, cache):
    rows=R.read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    cal=R.read(R.HERE/f'calibration_{ds}.json')
    archive={r['did']:r for r in map(json.loads,(R.ARCH/f'dialogs_{ds}.jsonl').open())}
    choices=R.read(R.ARCH/f'selected_{ds}_independent.json')
    samples=[]
    for row,verified in zip(rows,cal):
        row['cands']=[]
        for slot,tr in enumerate(archive[row['did']]['turns'][row['tid']]['arms']['independent']['chains']):
            raw=tr['pred_sql']; db=row['db']
            packet=cache[ds,raw,row['gold'],db]['value']; sql=packet['sql']
            assert sql==verified['sqls'][slot] and row['did']==verified['did'] and row['tid']==verified['tid']
            for s,value in packet['executions'].items():
                system._E[db,s]=value
            row['cands'].append(dict(slot=slot,sql=sql,raw=raw,r4=packet['r4'],ex_label=packet['labels'][sql]['normal']['ex']))
    system.set_ctx(rows)
    for row,chosen in zip(rows,choices):
        base=row['cands'][chosen['slot']]
        assert base['sql']==chosen['sql']
        p=option(row,system,base)
        if p:
            alt,x=p
            if alt['ex_label']!=base['ex_label']:
                samples.append((fold(row['db']),x,int(alt['ex_label'])))
    return rows,samples

def main():
    systems=R.E.load_frozen()
    cache=pickle.loads((R.ARCH/'candidate_cache.pkl').read_bytes())
    tables={};models={};meta={}
    for ds in ('sparc','cosql'):
        tables[ds],samples=prepare(ds,systems[ds]['S'],cache)
        for f in range(5):
            xx=[];yy=[]
            for group,x,y in samples:
                if group!=f:
                    xx.extend([x,-x]);yy.extend([y,1-y])
            m=LogisticRegression(C=.25,fit_intercept=False,solver='lbfgs').fit(xx,yy)
            models[ds,f]=m
            meta[f'{ds}-{f}']=dict(pairs=len(yy)//2,coef=m.coef_.tolist())
    R.write(OUT/'models.json',meta)
    for ds,rows in tables.items():
        system=systems[ds]['S'];system.set_ctx(rows)
        selector=R.V.C.Selector(system); outputs=[]
        for i,row in enumerate(rows):
            db=row['db'];f=fold(db)
            if not row['tid']: state=None
            selector.index=i
            chosen=selector.choose(row); proposal=option(row,system,chosen);probs=None;switched=False
            if proposal:
                alt,x=proposal
                probs=[float(models[src,f].predict_proba([x])[0,1]) for src in tables]
                if min(probs)>2/3:
                    chosen=alt;switched=True
                    selector.ledger[str(row['did'])]=R.V.C.T.contract(chosen['sql'],db,row['q'])
            sql,state,_=R.submit(row['q'],chosen['sql'],R.EXPS.parents[1]/'data'/ds/'database'/db/(db+'.sqlite'),state)
            outputs.append(dict(did=row['did'],tid=row['tid'],db=db,arms={'execution':dict(sql=sql,slot=chosen['slot'],switched=switched,probabilities=probs)}))
        R.write(OUT/f'cross_train_{ds}.json',outputs)
        print(ds,len(outputs),flush=True)
if __name__=='__main__':main()
