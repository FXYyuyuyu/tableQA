import json,sys
from pathlib import Path
from collections import defaultdict,Counter
H=Path(__file__).resolve().parent
E=H.parent
A=E/'e548b_public_context'
sys.path.insert(0,str(E/'e422_observed_exclusion'))
from guard import submit
def read(p):return json.loads(p.read_text())
def diff(x,y):
    return [[i for i in x if x[i]==v and y[i]!=v] for v in (True,False)]
report={}
for ds in ['sparc','cosql']:
    ref=read(A/'eval3'/f'paired_dev_{ds}.json')
    sites=read(E/'e552_scale'/f'sites_8_{ds}.json')
    calls=read(A/f'calls3_{ds}.json')
    assert sites.keys()==calls.keys()
    rows=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    path=sorted(H.glob(f'scored_{ds}_*.json'))
    sel=read(path[-1]) if path and (H/f'final_{ds}.json').exists() else None
    if sel: pick=read(H/f'final_{ds}.json')
    data=report[ds]={}
    pre={a:[s.strip() for s in (A/'eval3'/f'pred_{ds}_{a}.sql').read_text().splitlines() if s.strip()] for a in ['six','witness']}
    assert len(ref)==len(rows)==len(pre['six'])==len(pre['witness'])
    for name in ['six','wide','tie']+(['pick'] if sel else []):
        qm={};im={};n=0; match=0
        for i,r in enumerate(ref):
            d,t=r['did'],r['tid']
            key=f'{d}.{t}'
            if not t:state=None
            trigger=key in sites and name!='six' and (name=='wide' or len(set(sites[key]['sizes']))==1)
            if trigger:
                item=(pick if name=='pick' else calls)[key]['witness']
                assert item['previous']==prev,(name,ds,key)
                n+=1
            if name=='pick':
                s=sel[i]
                assert s['trigger']==trigger and (s['did'],s['tid'])==(d,t)
                prev=s['direct'];val=s['ts']['direct']
                match+=int('chosen_slot' in s)
            else:
                a='witness' if trigger else 'six'
                prev,state,_=submit(rows[i]['q'],pre[a][i],E.parents[1]/'data'/ds/'database'/r['db']/(r['db']+'.sqlite'),state)
                assert prev==r['sql'][a],key
                val=r['labels'][a]['ts']
            qm[key]=val
            im[d]=im.get(d,True) and val
        if name=='six':base=(qm,im)
        if name=='wide':wide=(qm,im)
        scores=dict(qm=sum(qm.values()),im=sum(im.values()),n=n,avg=6+n/len(qm),QM=100*sum(qm.values())/len(qm),IM=100*sum(im.values())/len(im))
        if name=='pick':scores['matched']=match
        if name!='six':
            scores['vs6']=[diff(qm,base[0]),diff(im,base[1])]
            scores['vs548b']=[diff(qm,wide[0]),diff(im,wide[1])]
        data[name]=scores
        print(ds,name,scores)
(H/'results.json').write_text(json.dumps(report,indent=2))
