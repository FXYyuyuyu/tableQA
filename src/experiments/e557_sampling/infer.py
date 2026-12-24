from pathlib import Path
import numpy as np
import json,csv,math,sys
from itertools import groupby
H=Path(__file__).resolve().parent;E=H.parent
datasets=['sparc','cosql'];B=100000;seed=557
full='--partial' not in sys.argv
def read(p):return json.loads(p.read_text())
def save(n,x):
    with (H/(n+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(x[0]));w.writeheader();w.writerows(x)
def prob(w,l):return min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
def ci(v):return [round(float(t),3) for t in np.percentile(100*v,[2.5,97.5])]
def key(r):return r['did'],r['tid'],r['db']
def fmt(x):return round(float(100*x),8)
stats=[];allrows=[];cov=[];events=[];splits=[];dbrows=[]
for ds in datasets:
    base=read(E/'e555_ablation'/f'paired_{ds}.json')
    ids=list(map(key,base))
    def match(p):
        a=read(p);assert list(map(key,a))==ids;return a
    sam=match(H/f'sampling_{ds}.json')
    e548=match(E/'e548b_public_context/eval3'/f'paired_dev_{ds}.json')
    methods={k:[int(x['arms'][k]['final']['ts']) for x in base] for k in ['base','raw6','repair6','select6','press']}
    for k in range(1,7):methods['sc'+str(k)]=[int(x['vote'][f'sc{k}']) for x in sam]
    assert methods['sc1']==methods['base']
    for k,p,arm in [('lexical','e548b_public_context/eval3','minimal'),('question','e547_public_state/eval3','question'),('no_dispute','e548d_no_dispute/eval2','witness'),('anchor','e548c_anchor_only/eval'+(E/'e548c_anchor_only/verified').read_text().strip(),'witness')]:
        methods[k]=[int(x['labels'][arm]['ts']) for x in match(E/p/f'paired_dev_{ds}.json')]
    old=match(E/'e396_dev_history/sampling'/f'paired_{ds}.json')
    pools={'sample_raw':[x['sc'] for x in sam],'diverse_raw':[x['private'] for x in sam],'sample_repaired':[x['arms']['sc7']['slots'][:6] for x in old],'diverse_repaired':[x['coverage']['six'] for x in e548]}
    if full:
        assert read(H/'qall_0/verified.json')==[]
        six=match(H/'qall_0'/f'paired_dev_{ds}.json')
        assert [x['coverage']['sixsc'] for x in six]==pools['sample_repaired']
        methods['sc_full']=[int(x['labels']['sixsc']['ts']) for x in six]
        rex=match(H/f'exec_{ds}.json')
        for k in ['sc_exec','diverse_exec']:methods[k]=[int(x[k]['ts']) for x in rex]
    for k,pool in pools.items():
        assert all(len(v)==6 for v in pool)
        for j in range(1,7):
            avg=np.mean([1-math.comb(6-sum(v),j)/math.comb(6,j) for v in pool])
            cov.append(dict(ds=ds,pool=k,K=j,mean_subset_cov=fmt(avg),prefix_cov=fmt(np.mean([any(v[:j]) for v in pool]))))
    names=list(methods)
    arr=np.array([methods[k] for k in names],dtype=int).T
    starts=np.flatnonzero([t==0 for d,t,db in ids])
    im=np.minimum.reduceat(arr,starts,axis=0)
    dbs=np.array([ids[i][2] for i in starts])
    assert len(dbs)==dict(sparc=422,cosql=293)[ds]
    for i,n in enumerate(names):
        stats.append(dict(ds=ds,method=n,N=len(arr),qm_hits=arr[:,i].sum(),QM=fmt(arr[:,i].mean()),D=len(im),im_hits=im[:,i].sum(),IM=fmt(im[:,i].mean())))
    for (d,t,db),x in zip(ids,arr):
        allrows.append(dict(ds=ds,did=d,tid=t,db=db,**dict(zip(names,x))))
    pairs=[('base','sc6'),('sc6','raw6'),('base','raw6'),('raw6','repair6'),('repair6','select6'),('select6','press'),('base','press'),('sc6','press'),('repair6','press'),('question','press'),('no_dispute','press'),('anchor','press'),('lexical','press')]
    if full:pairs.extend([('sc_exec','diverse_exec'),('sc_full','select6'),('sc_full','press')])
    dif=np.array([im[:,names.index(b)]-im[:,names.index(a)] for a,b in pairs]).T
    for i in np.flatnonzero(dif[:,5]):events.append(dict(ds=ds,did=ids[starts[i]][0],db=dbs[i],effect=int(dif[i,5])))
    for db in sorted(set(dbs)):
        mask=dbs==db
        dbrows.append(dict(ds=ds,db=db,N=int(mask.sum()),wins=int((dif[mask,5]>0).sum()),losses=int((dif[mask,5]<0).sum()),loo_net=int(dif[~mask,5].sum())))
    splits.append((dif,dbs))
save('scores',stats);save('coverage',cov);save('turns',allrows);save('arbitration_flips',events);save('by_db',dbrows)
rng=np.random.default_rng(seed)
def bootstrap(d):
    out=np.empty((B,d.shape[1]))
    for i in range(0,B,1000):
        ix=rng.integers(len(d),size=(1000,len(d)))
        out[i:i+1000]=np.bincount((ix+np.arange(1000)[:,None]*len(d)).ravel(),minlength=ix.size).reshape(ix.shape).astype(float)@d
    return out
dbs=sorted(set(splits[0][1]));assert set(dbs)==set(splits[1][1])
idx=rng.integers(len(dbs),size=(B,len(dbs)))
cnt=np.bincount((idx+np.arange(B)[:,None]*len(dbs)).ravel(),minlength=idx.size).reshape(idx.shape).astype(float)
draws=[];grouped=[]
for d,g in splits:
    draws.append(bootstrap(d))
    grouped.append(cnt@np.array([np.r_[sum(g==k),d[g==k].sum(0)] for k in dbs]))
results=[]
for ds,d,b,db in zip(datasets+['pooled'],[r[0] for r in splits]+[np.vstack([r[0] for r in splits])],draws+[sum(draws)],grouped+[sum(grouped)]):
    for j,(a,z) in enumerate(pairs):
        w,l=int((d[:,j]>0).sum()),int((d[:,j]<0).sum())
        lo,hi=ci(b[:,j]/len(d));dlo,dhi=ci(db[:,j+1]/db[:,0])
        r=dict(ds=ds,before=a,after=z,N=len(d),win=w,loss=l,delta_IM_pp=fmt(d[:,j].mean()),low=lo,high=hi,exact_p=prob(w,l),db_low=dlo,db_high=dhi)
        results.append(r)
        if a in ['select6','no_dispute','sc6','sc_full'] or (a=='base' and z=='press'):print(*r.values())
save('paired_im',results)
