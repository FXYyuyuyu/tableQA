from verify import H,read,verify
import json
import numpy as np
from collections import Counter
n=int((H/'verified').read_text())
assert not verify(n)
result={}
for ds in ('sparc','cosql'):
    calls=read(H/f'calls{n}_{ds}.json')
    extra=read(H/f'extra_{ds}.json')
    rows=read(H/f'eval{n}'/f'paired_dev_{ds}.json')
    if (H/'simple_verified').exists():
        m=int((H/'simple_verified').read_text())
        more=read(H/f'short{m}_{ds}.json')
        assert calls.keys()==more.keys()
        for k in calls:calls[k].update(more[k])
        for r,o in zip(rows,read(H/f'simple{m}'/f'paired_dev_{ds}.json')):
            assert (r['did'],r['tid'],r['sql']['six'])==(o['did'],o['tid'],o['sql']['six'])
            for k in ('labels','coverage','sql'):r[k].update(o[k])
    if (H/'gate_verified').exists():
        step=int((H/'gate_verified').read_text())
        more=read(H/f'conditional{step}_{ds}.json')
        for k in calls:calls[k].update({'safe_'+a:i for a,i in more[k].items()})
        for r,o in zip(rows,read(H/f'gate{step}'/f'paired_dev_{ds}.json')):
            assert (r['did'],r['tid'],r['sql']['six'])==(o['did'],o['tid'],o['sql']['six'])
            for k in ('labels','coverage','sql'):
                for a in ('delta','witness'):r[k]['safe_'+a]=o[k][a]
    T=len(rows)
    ids=np.array([int(r['did']) for r in rows])
    D=len(set(ids))
    lengths=np.bincount(ids)
    assert len(lengths)==D
    draws=np.random.default_rng(547).integers(0,D,(10000,D))
    denom=lengths[draws].sum(1)
    def change(x):
        return [int((x>0).sum()),int((x<0).sum())]
    def ci(x,d):
        return np.percentile(100*x[draws].sum(1)/d,[2.5,97.5]).round(3).tolist()
    def flags(a):
        q=np.array([r['labels'][a]['ts'] for r in rows],int)
        im=(np.bincount(ids,weights=1-q)==0).astype(int)
        cov=np.array([any(r['coverage'][a]) for r in rows],int)
        return q,im,cov
    keys=[f"{r['did']}.{r['tid']}" for r in rows]
    out={}
    for a in rows[0]['sql']:
        q,im,c=flags(a)
        counts=[int(v.sum()) for v in [q,im,c]]
        record=out[a]=dict(scores=counts,pct=[round(z*100/f,3) for z,f in zip(counts,(T,D,T))],effects={})
        active=np.array([len(r['coverage'][a])==7 for r in rows])
        record['p7']=int(active.sum())
        record['saved_pct']=round(100*(T-record['p7'])/(7*T),3)
        if a not in ('archive','six'):
            selected=[calls[k][a if a in calls[k] else a.removeprefix('wide_')] if k in calls else extra[k] for k in np.array(keys)[active]]
            requests=[read(H/'requests'/ds/(s['request']+'.json')) for s in selected]
            record['cost']=[sum(r['usage'][t+'_tokens'] for r in requests) for t in ('prompt','completion')]
            record['length_stops']=sum(r['finish']=='length' for r in requests)
            record['p7_correct']=sum(int(r['coverage'][a][-1]) for r in rows if len(r['coverage'][a])==7)
            record['fallback']=sum('"comparison":"unresolved"' in s['hint'] for s in selected)
            record['trigger_dialogs']=len(set(ids[active]))
            record['viable']=sum(all(rows[i]['labels'][a]['ts'] for i in range(j-int(rows[j]['tid']),j)) for j in np.where(active)[0])
        for b in rows[0]['sql']:
            if a==b:continue
            y,j,k=flags(b)
            dq=q-y;di=im-j
            record['effects'][b]=dict(qm=change(dq),im=change(di),coverage=change(c-k),im_win=np.where(di>0)[0].tolist(),im_loss=np.where(di<0)[0].tolist(),qm_ci=ci(np.bincount(ids,weights=dq),denom),im_ci=ci(di,D),off=change(dq[~active]),new_selected=int(((c>k)&(q>y)).sum()))
        print(ds,a,counts,record['pct'],record.get('cost'),record['effects'].get('six',{}).get('im'))
    cost=sum(read(H/f'input_{ds}.json').values())
    result[ds]=dict(turns=T,dialogs=D,archive_p7_estimated_input=cost,arms=out)
(H/'results.json').write_text(json.dumps(result,indent=2))
