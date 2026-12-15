"""Exclude previously discussed examples, with label-blind deterministic replacements."""
import hashlib
import sys

from run544 import HERE,EXPS,ARMS,archive,read,write,data_without_labels
from semantics import prepare_turn

KNOWN={
 'sparc':{'9','35','98','117','126','128','137','144','188','212','236','270','282','335','357'},
 'cosql':{'62','66','82','137','188','258','270','435','445','447'}
}

def run(ds):
    known=KNOWN[ds]
    initial=read(HERE/f'plan_natural_{ds}.json')
    targeted=read(HERE/f'plan_targeted_{ds}.json')
    previous=read(EXPS/'e543_native_evidence'/f'plan_{ds}.json')
    data=data_without_labels(ds)
    dbs={data[d][0][0] for d in previous['ids']}
    rank=lambda d:hashlib.sha256(f'544/scoped/v1/{ds}/{d}'.encode()).digest()
    eligible=[d for d in previous['reserve'] if d not in initial and d not in targeted and d not in known]
    swaps=sorted(eligible,key=lambda d:(data[d][0][0] in dbs,rank(d)))[:len(set(initial)&known)]
    fresh=archive(ds,swaps)
    kept={d:x for d,x in initial.items() if d not in known}
    for did in swaps:
        db=data[did][0][0]
        qs=[q for _,q in data[did]]
        donors=[[dict(sql=x[k]['pred_sql'],response=x[k]['response']) for k in (0,6)] for x in fresh[did]]
        kept[did]=dict(db=db,specs=[prepare_turn(ds,db,qs,i,p,donors[i-1] if i else ())
                                   for i,p in enumerate(donors)])
    assert len(kept)==len(initial) and not set(kept)&known
    write(HERE/f'plan_holdout_{ds}.json',kept)
    out=HERE/'rollouts'/'holdout'/ds
    out.mkdir(parents=True,exist_ok=True)
    for did in kept.keys()&initial.keys():
        for arm in ARMS:
            src=HERE/'rollouts'/'natural'/ds/f'{did}-{arm}.json'
            assert src.exists()
            link=out/src.name
            if not link.exists(): link.symlink_to(src)
    print(ds,'excluded',sorted(set(initial)&known),'replaced',swaps,flush=True)

if __name__=='__main__':
    run(sys.argv[1])
