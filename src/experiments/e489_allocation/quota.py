"""Enumerate observed native/donor assignments on the e471 common-prefix panel."""
import pickle
from collections import Counter
from itertools import product
from allocation489 import HERE, read, execute
from score487 import ARCHIVE, EXPS, frozen_system, select_rows, score_job
from run487 import chains, snapshots, sqls

PANEL=EXPS/'e471_repaired_consensus'


def run(ds):
    table=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    index={(r['did'],r['tid']):i for i,r in enumerate(table)}
    panel=read(PANEL/f'panel_{ds}.json')
    archived={r['did']:r for r in snapshots(ds) if r['did'] in {p['did'] for p in panel}}
    original={(r['did'],r['tid']):r for r in read(PANEL/f'paired_{ds}.json')}
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system()
    records=[]
    for p in panel:
        did,db=p['did'],p['db']
        ids=[index[did,t] for t in (0,1)]
        root=sqls(chains(archived[did]['turns'][0]))
        slots=[read(PANEL/'slots'/f'{ds}-{did}-{k}.json') for k in range(7)]
        native=[s['native']['sql'] for s in slots]
        force=[s['force']['sql'] for s in slots]
        prev=[execute(ds,db,s['native']['history'])[:2] for s in slots]
        donors=[s['force']['history'] for s in slots]
        assert len(set(donors))==1
        donor=execute(ds,db,donors[0])[1]
        already=sum(sig==donor for _,sig in prev)
        counts=Counter(sig for _,sig in prev)
        eligible=[k for k,(status,sig) in enumerate(prev) if k not in (1,2,4) and sig!=donor and
                  not (status=='ok' and counts[sig]>=2)]
        assignments={}
        for bits in product((0,1),repeat=7):
            mask=tuple(k for k,v in enumerate(bits) if v)
            pool=tuple(force[k] if bits[k] else native[k] for k in range(7))
            assignments[mask]=pool
        pools={v:str(i) for i,v in enumerate(dict.fromkeys(assignments.values()))}
        seq={name:list(pool) for pool,name in pools.items()}
        inputs=[(ids[0],table[ids[0]],dict.fromkeys(seq,root)),(ids[1],table[ids[1]],seq)]
        jobs={(ds,s,r['gold'],db) for _,r,ss in inputs for pool in ss.values() for s in pool}
        output=select_rows(ds,inputs,jobs,list(seq),cache,{ds:{'S':system}})
        ref=original[did,1]
        def chosen(mask):
            return output[1]['arms'][pools[assignments[mask]]]['chosen']
        assert chosen(())==ref['arms']['native']['chosen']
        assert chosen(tuple(range(7)))==ref['arms']['force']['chosen']
        grades={s:v for a,arm in ref['arms'].items() for s,v in zip(arm['slots'],ref['slot_labels'][a])}
        for arm in ref['arms']:
            grades[ref['arms'][arm]['chosen']]=ref['labels'][arm]['ts']
        for pool in seq:
            s=output[1]['arms'][pool]['chosen']
            if s not in grades:
                _,v=score_job(('train',ds,db,s,table[ids[1]]['gold']))
                grades[s]=v['ts']
        room=max(0,4-already)
        allowed=[mask for mask in assignments if set(mask)<=set(eligible) and len(mask)<=room]
        weak=tuple(k for k in eligible if prev[k][0] in ('empty','error'))[:room] if donor is not None else ()
        records.append(dict(did=did,db=db,native=grades[chosen(())],force=grades[chosen(tuple(range(7)))],
            first=original[did,0]['labels']['native']['ts'], quota=grades[chosen(weak)],assigned=list(weak),
            raw_anchor_support=already,variants=len(seq),oracle=any(grades[chosen(m)] for m in assignments),
            quota_oracle=any(grades[chosen(m)] for m in allowed), feasible=len(allowed)))
    return records


if __name__=='__main__':
    import json
    out={ds:run(ds) for ds in ('sparc','cosql')}
    (HERE/'quota.json').write_text(json.dumps(out,indent=2)+'\n')
