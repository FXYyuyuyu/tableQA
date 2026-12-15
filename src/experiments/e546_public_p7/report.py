from pathlib import Path
import json
import numpy as np
from collections import defaultdict,Counter
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
summary={}
for ds in ('sparc','cosql'):
    plan=read(H/f'plan_dev_{ds}.json')
    rows=read(H/'eval'/f'paired_dev_{ds}.json')
    mult=read(H/'eval3'/f'paired_dev_{ds}.json')
    for r,m in zip(rows,mult):
        assert (r['did'],r['tid'],r['sql']['archive'])==(m['did'],m['tid'],m['sql']['archive'])
        for k in ('labels','coverage','sql'):
            for a,v in m[k].items():
                if a!='archive':r[k]['all_'+a]=v
    if (H/'mineval'/f'paired_dev_{ds}.json').exists():
        for r,m in zip(rows,read(H/'mineval'/f'paired_dev_{ds}.json')):
            assert (r['did'],r['tid'])==(m['did'],m['tid'])
            for k in ('sql','coverage','labels'):r[k]['strong_minimal']=m[k]['strong_minimal']
    if (H/'minrights'/f'paired_dev_{ds}.json').exists():
        for r,m in zip(rows,read(H/'minrights'/f'paired_dev_{ds}.json')):
            assert (r['did'],r['tid'],r['sql']['strong_minimal'])==(m['did'],m['tid'],m['sql']['strong_minimal'])
            for k in ('sql','coverage','labels'):r[k].update(m[k])
    route=read(H/f'route_{ds}.json')
    for r in rows:
        conflict=route.get(r['did'],{}).get('conflict',False)
        for k in ('labels','coverage','sql'):
            for a in ('horizontal','public'):
                r[k]['conditional_strong_'+a]=r[k]['strong_'+(a if conflict else 'old')]
    gids=np.array([int(r['did']) for r in rows])
    D=len(set(gids));N=len(rows)
    assert max(gids)==D-1
    draws=np.random.default_rng(546).integers(0,D,(10000,D))
    lengths=np.bincount(gids)[draws].sum(1)
    def pairs(x):return [int((x>0).sum()),int((x<0).sum())]
    def interval(x,denom):return np.percentile(x[draws].sum(1)*100/denom,[2.5,97.5]).round(3).tolist()
    def arr(a):
        q=np.array([int(r['labels'][a]['ts']) for r in rows])
        im=np.array(np.bincount(gids,weights=1-q)==0,dtype=int)
        rec=np.array([int(r['coverage'][a][-1]) for r in rows])
        cov=np.array([int(any(r['coverage'][a])) for r in rows])
        return q,im,rec,cov
    result={}
    for a in rows[0]['labels']:
        q,im,rec,cov=arr(a)
        scores=[int(v.sum()) for v in (q,im,rec,cov)]
        result[a]=dict(scores=scores,percent=[round(100*v/n,3) for v,n in zip(scores,[N,D,N,N])],effects={})
        if a=='archive':continue
        gate='strong' if 'strong' in a else 'gap'
        active=[]
        for r in rows:
            valid=[int(t) for t,p in plan.get(r['did'],{}).get('sites',{}).items() if (p['size'][1]>=2 if gate=='strong' else p['size'][0]>p['size'][1])]
            active.append(r['tid'] in (valid if a.startswith('all_') else valid[:1]))
        mask=np.array(active)
        result[a]['trigger']=sum(active)
        refs=['archive',gate+'_control']
        for x in ('public','horizontal','old','minimal'):
            if x in a:refs.append(a.replace(x,'control'))
        if 'public' in a:refs.append(a.replace('public','horizontal'))
        if a.endswith(('_direct','_endorsed')):refs.append(a.rsplit('_',1)[0])
        if a.startswith('all_'):refs.append(a[4:])
        if a=='strong_minimal':refs.append('strong_old')
        if a.startswith('conditional'):refs=['archive','strong_control','strong_old','conditional_strong_horizontal']
        for b in dict.fromkeys(refs):
            if a==b:continue
            p,j,r0,c0=arr(b)
            changes=q-p
            result[a]['effects'][b]=dict(qm=pairs(changes),im=pairs(im-j),im_win=np.where(im>j)[0].tolist(),im_loss=np.where(im<j)[0].tolist(),qm_ci=interval(np.bincount(gids,weights=changes),lengths),im_ci=interval(im-j,D),receiver=pairs((rec-r0)[mask]),coverage=pairs(cov-c0),on=pairs(changes[mask]),off=pairs(changes[~mask]))
    summary[ds]=dict(N=N,D=D,results=result)
    for a,o in result.items():
        print(ds,a,o['scores'],o['effects'].get('archive',{}).get('im'))
    reqs=[read(f) for f in (H/'requests'/ds).glob('*.json')]
    summary[ds]['actual_requests']=[len(reqs),sum(x['usage']['prompt_tokens'] for x in reqs),sum(x['usage']['completion_tokens'] for x in reqs)]
    for gate,folder in [('strong',H),('gap',H),('all_gap',H/'pass3'),('strong',H/'minimal')]:
        for a in (('minimal',) if folder==H/'minimal' else ('control','horizontal','public')):
            if gate+'_'+a not in result:continue
            uses=[]
            for p in (folder/'dev'/ds).glob('*.json'):
                for t in read(p)['turns']:
                    info=t['arms'][gate.removeprefix('all_')+'_'+a]
                    if info.get('request'):uses.append(read(H/'requests'/ds/(info['request']+'.json'))['usage'])
            result[gate+'_'+a]['suffix_tokens']=[len(uses),sum(x['prompt_tokens'] for x in uses),sum(x['completion_tokens'] for x in uses)]
(H/'results.json').write_text(json.dumps(summary,indent=2))
