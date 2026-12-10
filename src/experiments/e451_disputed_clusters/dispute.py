from collections import defaultdict
import hashlib
import numpy as np
from pathlib import Path
import pickle,sys
from sklearn.linear_model import LogisticRegression
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e448_cluster_scores'))
import rank as R

def fold(db):return int(hashlib.sha256(('e451:'+db).encode()).hexdigest(),16)%5

def option(row,S,chosen):
    groups=defaultdict(list)
    for i,c in enumerate(row['cands']):
        e=S.exq(c['sql'],row['db']) if c['sql'] else None
        if e is not None:groups[e['sig']].append(i)
    top=sorted(groups.values(),key=lambda g:(-len(g),-(chosen['slot'] in g),g[0]))[:2]
    if len(top)!=2 or not any(chosen['slot'] in g for g in top):return None
    b=next(g for g in top if chosen['slot'] in g);a=next(g for g in top if g!=b)
    alt=S.select(dict(row,cands=[row['cands'][i] for i in a]),prune=False,use_route=False)
    def vec(g,c):
        ex=S.exq(c['sql'],row['db']);presence=[int(i in g) for i in range(7)]
        return np.array((presence+[0]*7 if not row['tid'] else [0]*7+presence)+[len(g),int(ex['n']==0),R.features(row['q'],c['sql'],False),min(6,ex['ncol'])],dtype=float)
    return alt,vec(a,alt)-vec(b,chosen)

def main():
    cache=pickle.loads((R.ARCH/'candidate_cache.pkl').read_bytes())
    systems=R.E.load_frozen()
    training=defaultdict(list);tables={}; refs={}
    for ds in ('sparc','cosql'):
        S=systems[ds]['S']
        archive={g['did']:g for g in map(__import__('json').loads,(R.ARCH/f'dialogs_{ds}.jsonl').open())}
        tables[ds]=R.read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        refs[ds]=R.read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        chosen=R.read(R.ARCH/f'selected_{ds}_independent.json')
        for t,cal in zip(tables[ds],R.read(R.HERE/f'calibration_{ds}.json')):
            cs=[]
            for i,tr in enumerate(archive[t['did']]['turns'][t['tid']]['arms']['independent']['chains']):
                raw=tr['pred_sql'];p=cache[ds,raw,t['gold'],t['db']]['value'];sql=p['sql']
                for s,x in p['executions'].items():S._E[t['db'],s]=x
                assert (t['did'],t['tid'],sql)==(cal['did'],cal['tid'],cal['sqls'][i])
                cs.append(dict(raw=raw,sql=sql,slot=i,r4=p['r4'],label=cal['flags'][i]))
            t['cands']=cs
        S.set_ctx(tables[ds])
        for t,c in zip(tables[ds],chosen):
            base=t['cands'][c['slot']]
            assert base['sql']==c['sql']
            proposal=option(t,S,base)
            if proposal:
                alt,x=proposal
                if alt['label']!=base['label']:training[ds].append((fold(t['db']),x,int(alt['label'])))
    models={}
    for ds,items in training.items():
        for f in range(5):
            xx=[];yy=[]
            for other,x,y in items:
                if other!=f:xx.extend([x,-x]);yy.extend([y,1-y])
            models[ds,f]=LogisticRegression(C=.25,fit_intercept=False,solver='lbfgs').fit(xx,yy)
    R.write(HERE/'models.json',{f'{ds}-{f}':dict(coef=m.coef_.tolist(),training_pairs=sum(k!=f for k,x,y in training[ds])) for (ds,f),m in models.items()})
    for ds,rows in tables.items():
        S=systems[ds]['S'];S.set_ctx(rows);selector=R.V.C.Selector(S);outputs=[]
        for i,(row,ref) in enumerate(zip(rows,refs[ds])):
            db=row['db'];f=fold(db)
            if not row['tid']:state=None
            selector.index=i
            c=selector.choose(row);p=option(row,S,c);probs=None
            if p:
                alt,x=p
                probs=[float(models[src,f].predict_proba([x])[0,1]) for src in ('sparc','cosql')]
                if min(probs)>2/3:
                    c=alt;selector.ledger[str(row['did'])]=R.V.C.T.contract(c['sql'],db,row['q'])
            s,state,_=R.submit(row['q'],c['sql'],EXPS.parents[1]/'data'/ds/'database'/db/(db+'.sqlite'),state)
            outputs.append(dict(did=row['did'],tid=row['tid'],db=db,arms=dict(dispute=dict(sql=s,slot=c['slot'],probabilities=probs))))
        R.write(HERE/f'cross_train_{ds}.json',outputs)
if __name__=='__main__':main()
