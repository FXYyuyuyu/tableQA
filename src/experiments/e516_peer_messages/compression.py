from collections import Counter,defaultdict
import numpy as np
from common516 import HERE,X,read,save,subset

def group_gap(groups,flags,ks):
    groups=[sorted(set(g)&set(ks)) for g in groups];groups=sorted((g for g in groups if g),key=lambda g:(-len(g),g[0]))
    cg=[g for g in groups if any(flags[k] for k in g)]
    if not cg:return 'correct_absent'
    gap=len(groups[0])-len(cg[0])
    return str(gap) if gap<=2 else '3+'

def summarize(ds):
    r4=read(HERE/f'final4_{ds}.json');old=read(next(X.glob(f'e429*/paired_{ds}.json')))
    fb=read(next(X.glob(f'e498*/features_dev_{ds}.json')));rep=read(HERE/f'replay_{ds}.json')
    replay={a:[r for r in rep if r['mode']==a] for a in ('independent','shared_all')}
    ks=subset(ds)[0];keys=('I7','S7','I4','S4')
    hist=defaultdict(list);splits=defaultdict(Counter);flipbins=defaultdict(Counter);movements=Counter();details=[]
    for i,(r,k,f) in enumerate(zip(old,r4,fb)):
        ii,ss=(r['arms'][a]['final']['ts'] for a in ('independent','shared'))
        z=[ii,ss,k['ind4']['ts'],k['share4']['ts']]
        hist[r['did']].append((z,r['tid']));case={}
        if f['miss']:
            assert f['tid'] and not f['base'] and any(f['flags'])
            for name,kept in [('7',range(7)),('4',ks)]:
                case[name]=group_gap([g['slots'] for g in f['g']],f['flags'],kept)
                splits[name][case[name]]+=1
            movements[(case['7'],case['4'])]+=1
        for name,x,y,index in [('7',ii,ss,range(7)),('4',z[2],z[3],ks)]:
            if x==y or not r['tid']:continue
            direction='win' if y else 'loss';pre=replay['independent'][i];post=replay['shared_all'][i]
            for side,it in [('ind',pre),('shared',post)]:
                bucket=group_gap(it['groups'],it['flags'],index)
                flipbins[name+'_'+direction+'_'+side][bucket]+=1
        details.append(dict(i=i,did=r['did'],tid=r['tid'],db=r['db'],scores=dict(zip(keys,z)),miss_gap=case))
    blocks=[np.array([z for z,_ in v],dtype=int) for v in hist.values()]
    rng=np.random.default_rng(516);ix=rng.integers(len(blocks),size=(10000,len(blocks)))
    result={}
    for name,arrays,den in [('QM',np.array([x.sum(0) for x in blocks]),np.array([len(x) for x in blocks])),('IM',np.array([x.all(0) for x in blocks],int),np.ones(len(blocks),int))]:
        gap=arrays[:,3]-arrays[:,2]-arrays[:,1]+arrays[:,0]
        res=[int(x) for x in arrays.sum(0)]
        result[name]=dict(scores=dict(zip(keys,res)),den=int(den.sum()),interaction=int(gap.sum()),pp=100*gap.sum()/den.sum(),
                          interval=np.percentile(100*gap[ix].sum(1)/den[ix].sum(1),[2.5,97.5]).tolist())
    outcomes=defaultdict(Counter)
    for z in details:
        for n in ('7','4'):
            a,b=(z['scores'][s+n] for s in ('I','S'));outcomes[n]['w']+=b and not a;outcomes[n]['l']+=a and not b
    save(HERE/f'gap_events_{ds}.json',details)
    return dict(ks=[k+1 for k in ks],metrics=result,flips=outcomes,miss=splits,flipbins=flipbins,transitions={str(k):v for k,v in movements.items()})
if __name__=='__main__':
    out={ds:summarize(ds) for ds in ('sparc','cosql')};save(HERE/'compression.json',out)
    for ds,r in out.items(): print(ds,r['metrics'],r['flips'],r['miss'])
