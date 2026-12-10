import json,sys
from pathlib import Path
from collections import defaultdict
from priors import H,ROOT,read,write
X=H.parent
sys.path.insert(0,str(next(X.glob('e422_*'))))
from guard import submit
def paired(rows,b,a):
    qm=[0,0];im=[0,0];groups=defaultdict(list)
    for r in rows:
        u,v=r[b],r[a]
        if u!=v:qm[int(u)]+=1
        groups[r['did']].append((u,v))
    for group in groups.values():
        u,v=map(all,zip(*group))
        if u!=v:im[int(u)]+=1
    return dict(qm=qm,im=im)
def dev(ds,folder='dev'):
    src=read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
    official=read(next(X.glob('e422*/paired_dev_'+ds+'.json')))
    graded=read(H/folder/f'paired_{ds}.json')
    predictions=read(H/folder/f'final_{ds}.json')
    assert len(src)==len(official)==len(graded)==len(predictions['typed_select'])
    rows=[]
    for i,(m,r,g) in enumerate(zip(src,official,graded)):
        assert (str(m['did']),m['tid'],m['db'])==(r['did'],r['tid'],r['db'])==(g['did'],g['tid'],g['db'])
        if not r['tid']:states={}
        out=dict(did=r['did'],tid=r['tid'])
        for mode in g['arms']:
            seq=predictions[mode]
            db=r['db'];s,states[mode],_=submit(m['q'],seq[i],ROOT/'data'/ds/'database'/db/(db+'.sqlite'),states.get(mode))
            if mode=='typed_select':assert s==r['sql']
            if s==r['sql']:out[mode]=r['after']['ts']
            elif s==seq[i]:out[mode]=g['arms'][mode]['final']['ts']
            else:
                sys.path.insert(0,str(next(X.glob('e434_*'))))
                from score_experiments import score_job
                out[mode]=score_job(('dev',ds,db,s,m['gold']))[1]['ts']
        rows.append(out)
    if folder=='strict_dev':return dict(**read(H/f'strict_dev_cost_{ds}.json'),**paired(rows,'typed_select','strict'))
    if folder=='extra':
        return dict(counts=read(H/f'extra_counts_{ds}.json'),**{m:paired(rows,'typed_select',m) for m in ('prior','stage','stage_direct')},vs_staged=paired(rows,'stage','stage_direct'))
    return dict(n=len(rows),dialogs=len({r['did'] for r in rows}),trigger=len(read(H/f'dev_triggers_{ds}.json')),**paired(rows,'typed_select','direct'))
def report(ds):
    s=read(H/f'stage_{ds}.json');prior=read(H/f'prior_{ds}.json')
    # The prior diagnostic and end-to-end prior replay have distinct filenames.
    native=read(next(X.glob('e467*/paired_'+ds+'.json')))
    info=read(next(X.glob('e467*/policy_train_'+ds+'.json')))
    for r,a in zip(s,native):r['native']=a['labels']['adaptive']['ts']
    triggered=sum(r['trigger'] for r in s)
    strict=read(H/f'strict_{ds}.json')
    return dict(strict_train=dict(stops=sum(r['trigger'] for r in strict),charged=read(H/f'strict_cost_{ds}.json'),**paired(strict,'base','ts')),strict_dev=dev(ds,'strict_dev'),dev=dev(ds),extra_dev=dev(ds,'extra'),stage=dict(n=len(s),trigger=triggered,charged=sum(r['requests'] for r in info)+triggered,backfill=sum(r['requests']-r['visible'] for r in info),vs_seven=paired(s,'base','ts'),vs_stage=paired(s,'native','ts')),projection=paired(prior,'base','ts'))
if __name__=='__main__':write(H/'report.json',{ds:report(ds) for ds in ('sparc','cosql')})
