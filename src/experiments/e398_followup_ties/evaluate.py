"""Single registered comparison; paired turn- and dialogue-level metrics."""
from collections import Counter,defaultdict
import hashlib
import json
import numpy as np
from review import OUT,read,load,dialogues,choose,supporters
from limited import allow

def effects(groups,mask):
    arrays={m:np.asarray(data)[mask] for m,data in groups.items()}
    b=arrays['base']
    draws=np.random.default_rng(398).integers(len(b),size=(10000,len(b)))
    out={}
    for m,arr in arrays.items():
        metrics={}
        for i,key in enumerate(['QM-EM','QM-EX','QM-TS','IM-EM','IM-EX','IM-TS']):
            den=b[:,6] if i<3 else np.ones(len(b))
            diff=arr[:,i]-b[:,i]
            metrics[key]=dict(score=100*arr[:,i].sum()/den.sum(),delta=100*diff.sum()/den.sum(),
                              interval=np.percentile(100*diff[draws].sum(axis=1)/den[draws].sum(axis=1),[2.5,97.5]).tolist())
        out[m]=metrics
    return out

def evaluate(ds,cache,em):
    old_ids={r['did'] for r in read(OUT/'cases.json') if r['ds']==ds}
    groups=defaultdict(list); details=[];ids=[];wins=defaultdict(Counter)
    for rows in dialogues(ds,cache,em):
        ids.append(rows[0]['did'])
        for mode in ['base','e397','limited']:
            prev=set();previous=None;flags=[]
            for r in rows:
                b=r['k'];k=b
                if mode!='base':
                    n=choose(r['sig'],b,prev)
                    if n!=b:
                        reason=allow(r['q'],previous,r['sql'][b],r['sql'][n]) if mode=='limited' else 'use'
                        if reason=='use':k=n
                        details.append(dict(ds=ds,did=r['did'],tid=r['j'],mode=mode,reason=reason,
                                            original=b,proposed=n,chosen=k))
                flags.append([int(r['lab'][k][m]) for m in ['em','ex','ts']])
                prev=supporters(r['sig'],k);previous=r['sql'][k]
            labels=np.array(flags)
            if mode=='base':base=labels
            qm=labels[:,2]-base[:,2]
            im=int(labels[:,2].all())-int(base[:,2].all())
            wins[mode].update(turn_wins=int((qm>0).sum()),turn_losses=int((qm<0).sum()),dialogue_wins=int(im>0),dialogue_losses=int(im<0))
            groups[mode].append([*labels.sum(axis=0),*labels.all(axis=0),len(rows)])
    mask=np.array([did not in old_ids for did in ids])
    metrics=effects(groups,np.ones(len(ids),dtype=bool))
    before=read(OUT.parent/'e397_history_selection/report.json')[ds]['metrics']['selector']
    assert all(abs(v['score']-before[k]['score'])<1e-9 for k,v in metrics['e397'].items())
    return dict(dialogues=len(ids),turns=sum(t[-1] for t in groups['base']),metrics=metrics,wins=wins,
                outside_case_dialogues=int(mask.sum()),outside=effects(groups,mask),events=details)
if __name__=='__main__':
    assert hashlib.sha256((OUT/'PROTOCOL.md').read_bytes()).hexdigest()==(OUT/'protocol.sha256').read_text().split()[0]
    cache,em=load()
    report={ds:evaluate(ds,cache,em) for ds in ('sparc','cosql')}
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    for ds,r in report.items():
        for m,t in r['metrics'].items():
            print(ds,m,[round(v['delta'],3) for v in t.values()],r['wins'][m])
        print(Counter(x['reason'] for x in r['events'] if x['mode']=='limited'),r['outside_case_dialogues'])
