from verify import *
import numpy as np
from scipy.stats import binomtest
n=int((H/'verified').read_text())
assert not verify(n)
B=H.parent/'e547_public_state'
report={}
for ds in ('sparc','cosql'):
    rows=read(H/f'eval{n}'/f'paired_dev_{ds}.json')
    calls=read(H/f'calls{n}_{ds}.json')
    audit=read(H.parent/'e548_public_retrieval'/f'audit_{ds}.json')
    native=read(H.parent/'e548_public_retrieval'/f'native_{ds}.json')
    assert all(a==b for a,b in native.values())
    for folder,arms in [('eval3',{'question':'question','witness':'old_witness'}),('simple2',{'minimal':'old_minimal'}),('gate1',{'witness':'safe'})]:
        for r,o in zip(rows,read(B/folder/f'paired_dev_{ds}.json')):
            assert (r['did'],r['tid'],r['sql']['six'])==(o['did'],o['tid'],o['sql']['six'])
            for source,a in arms.items():
                for field in ['labels','coverage','sql']:r[field][a]=o[field][source]
    ids=np.array([int(r['did']) for r in rows])
    lengths=np.bincount(ids)
    N=len(rows);D=len(lengths)
    draws=np.random.default_rng(548).integers(0,D,(10000,D))
    denom=lengths[draws].sum(1)
    def counts(v):return [int((v>0).sum()),int((v<0).sum())]
    def ci(v,d):return np.percentile(100*v[draws].sum(1)/d,[2.5,97.5]).round(3).tolist()
    def flags(a):
        q=np.array([int(r['labels'][a]['ts']) for r in rows])
        im=(np.bincount(ids,weights=1-q)==0).astype(int)
        cov=np.array([int(any(r['coverage'][a])) for r in rows])
        return q,im,cov
    out={}
    for a in rows[0]['sql']:
        q,im,c=flags(a)
        item=out[a]=dict(scores=[int(i.sum()) for i in [q,im,c]],effects={})
        if a in ('minimal','witness'):
            items=[r[a] for r in calls.values()]
            req=[read(H/'requests'/ds/(v['request']+'.json')) for v in items]
            item.update(changed=sum(v['original']!=v['selected'] for v in items),
                        token=[sum(u['usage'][z+'_tokens'] for u in req)for z in ['prompt','completion']],
                        p7=sum(r['coverage'][a][6] for r in rows if len(r['coverage'][a])==7))
        for b in rows[0]['sql']:
            if a==b:continue
            y,j,k=flags(b)
            u=q-y;v=im-j
            w,l=counts(v)
            item['effects'][b]=dict(qm=counts(u),im=[w,l],cover=counts(c-k),win=np.where(v>0)[0].tolist(),loss=np.where(v<0)[0].tolist(),im_p=binomtest(w,w+l).pvalue if w+l else 1,qm_ci=ci(np.bincount(ids,weights=u),denom),im_ci=ci(v,D))
        print(ds,a,item['scores'],item.get('changed'),item.get('p7'),item.get('token'))
    report[ds]=out
    for key,sub in [('all',audit),('first',{k:audit[k] for k in native})]:
        print(ds,key,len(sub),sum(v['old']!=v['new'] for v in sub.values()),sum(v['old'][0]!=v['new'][0] for v in sub.values()))
(H/'results.json').write_text(json.dumps(report,indent=2))
