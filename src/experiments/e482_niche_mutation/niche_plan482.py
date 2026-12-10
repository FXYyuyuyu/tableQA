"""Find the E1 full target set and a deterministic, exposure-matched safety panel."""
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

from common482 import DATASETS, EXPS, HERE, chains, mirror, niche, read, snapshots, sqls, write
from score480 import ARCHIVE, score_job


def plan(ds,cache):
    known = {(r['did'],r['tid']):r for r in mirror(ds)}
    meta = {(r['did'],r['tid']):r for r in
            read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
    targets, controls, labels = [], [], {}
    for d in snapshots(ds):
        did,db=d['did'],d['db']
        pools=[sqls(chains(t)) for t in d['turns']]
        grades=[known[did,j] for j in range(len(pools))]
        all_correct=all(r['labels']['ts'] for r in grades)
        first_control=None
        for tid in range(1,len(pools)):
            previous, current = grades[tid-1:tid+1]
            route=niche(ds,db,pools[tid-1],previous['selected'])
            row=dict(did=did,db=db,tid=tid,length=len(pools),route=route)
            if all_correct and route and first_control is None:
                first_control=row
            if not previous['labels']['ts'] or current['labels']['ts'] or not any(current['correct']):
                continue
            gold=meta[did,tid-1]['gold']
            keys=[('train',ds,db,s,gold) for s in pools[tid-1]]
            for k,raw in zip(keys,pools[tid-1]):
                prep=cache[ds,raw,gold,db]['value']
                if prep['sql']==raw:
                    labels[k]=prep['labels'][raw]['normal']['ts']
            row['keys']=keys
            targets.append(row)
        if first_control:
            controls.append(first_control)
    jobs={tuple(k) for r in targets for k in r['keys']}-labels.keys()
    print(ds,'raw target label jobs',len(jobs),flush=True)
    with ProcessPoolExecutor(6) as pool:
        for k,g in pool.map(score_job,sorted(jobs),chunksize=2):
            labels[k]=g['ts']
    targets=[dict(r,private_wrong=[k for k,key in enumerate(r['keys']) if not labels[key]])
             for r in targets if not all(labels[k] for k in r['keys'])]
    for row in targets:
        row.pop('keys')
    assert len(targets)=={'sparc':35,'cosql':37}[ds],(ds,len(targets))
    # Keep every target in the denominator. A dialog can carry more than one target turn.
    grouped={}
    for row in targets:
        group=grouped.setdefault(row['did'],dict(did=row['did'],db=row['db'],length=row['length'],
                                                cohort='target',exposures=[]))
        group['exposures'].append(row)
    controls.sort(key=lambda r:sha256(f'e482-controls/1/{ds}/{r["did"]}'.encode()).digest())
    # Split the 50 all-correct controls evenly by dataset. Route details are observed before generation.
    assert len(controls)>=25
    for row in controls[:25]:
        grouped[row['did']]=dict(did=row['did'],db=row['db'],length=row['length'],
                                 cohort='control',exposures=[row])
    stats=Counter()
    for d in grouped.values():
        exposures=[x for x in d['exposures'] if x['route']]
        stats[d['cohort']+'_turns']+=len(d['exposures'])
        stats[d['cohort']+'_triggered']+=len(exposures)
        stats[d['cohort']+'_reset_slots']+=sum(len(x['route']['reset']) for x in exposures)
        stats[d['cohort']+'_mutation_slots']+=sum(len(x['route']['mutation']) for x in exposures)
        stats[d['cohort']+'_dialogues']+=1
        if exposures:
            stats[d['cohort']+'_suffix']+=d['length']-exposures[0]['tid']
    write(HERE/f'niche_plan_{ds}.json',dict(dialogues=list(grouped.values()),counts=stats))
    print(ds,dict(stats),flush=True)


if __name__=='__main__':
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    for ds in DATASETS:
        plan(ds,cache)
