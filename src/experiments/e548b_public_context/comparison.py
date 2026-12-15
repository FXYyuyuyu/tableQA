from verify import *
import numpy as np
from scipy.stats import binomtest
B=H.parent/'e547_public_state'
C=H.parent/'e548c_anchor_only'
n=int((H/'verified').read_text())
assert not verify(n)
output={}
for ds in ('sparc','cosql'):
    records=read(H/f'eval{n}'/f'paired_dev_{ds}.json')
    ids=np.array([int(r['did']) for r in records])
    lengths=np.bincount(ids)
    draws=np.random.default_rng(548).integers(len(lengths),size=(10000,len(lengths)))
    denom=lengths[draws].sum(1)
    variants={'six':(records,'six'),'archive':(records,'archive'),'all_words':(records,'minimal'),'dispute':(records,'witness'),
              'question':(read(B/f'eval3/paired_dev_{ds}.json'),'question'),
              'e547':(read(B/f'gate1/paired_dev_{ds}.json'),'witness'),
              'e546':(read(H.parent/'e546_public_p7/mineval'/f'paired_dev_{ds}.json'),'strong_minimal')}
    if (C/'verified').exists():
        m=int((C/'verified').read_text())
        variants['anchor']=(read(C/f'eval{m}'/f'paired_dev_{ds}.json'),'witness')
    other=H.parent/'e548d_no_dispute'
    if (other/'verified').exists():
        m=int((other/'verified').read_text())
        variants['no_dispute']=(read(other/f'eval{m}'/f'paired_dev_{ds}.json'),'witness')
    def arr(name):
        rows,a=variants[name]
        assert [(r['did'],r['tid']) for r in rows]==[(r['did'],r['tid']) for r in records]
        q=np.array([int(r['labels'][a]['ts']) for r in rows])
        d=(np.bincount(ids,weights=1-q)==0).astype(int)
        c=np.array([int(any(r['coverage'][a])) for r in rows])
        return q,d,c
    def cnt(x):return [int((x>0).sum()),int((x<0).sum())]
    def ci(x,total):return np.percentile(100*x[draws].sum(1)/total,[2.5,97.5]).round(3).tolist()
    out={}
    for a in variants:
        q,d,c=arr(a)
        stats=out[a]=dict(scores=[int(x.sum())for x in (q,d,c)],effects={})
        for b in variants:
            if a==b:continue
            y,j,k=arr(b)
            u,v=q-y,d-j
            w,l=cnt(v)
            stats['effects'][b]=dict(qm=cnt(u),im=[w,l],coverage=cnt(c-k),win=np.where(v>0)[0].tolist(),loss=np.where(v<0)[0].tolist(),im_ci=ci(v,len(lengths)),qm_ci=ci(np.bincount(ids,weights=u),denom),p=binomtest(w,w+l).pvalue if w+l else 1)
    output[ds]=out
    print(ds,{k:x['scores'] for k,x in out.items()})
    for k,x in out['dispute']['effects'].items():print(k,x)
(H/'comparison.json').write_text(json.dumps(output,indent=2))
