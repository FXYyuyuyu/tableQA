"""Measure pooled, guarded and counterfactual offspring on complete frozen train mirrors."""
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from local486 import HERE, identity, mirror, project, simple, write
from run484 import chains, read, snapshots
DS=sys.argv[1]
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
from score482 import ARCHIVE, count_pairs, frozen_system, raw_metrics, score_job, select_rows

POLICIES=('local','same','plain','shared')


def run(ds):
    plans={a:{} for a in POLICIES}
    for a,tag in [('local',''),('same','same_')]:
        for e in read(HERE/f'{tag}plan_{ds}.json')['events']:
            plans[a][e['did'],e['tid']]=e
    gp=read(HERE/f'ground_plan_{ds}.json')
    reasons={a:Counter() for a in ('plain','shared')}
    for r in gp:
        e=read(HERE/'ground_events'/f"{ds}-{r['did']}-{r['tid']}.json")
        for a,v in e['arms'].items():
            reasons[a][v['reason']]+=1
            if v['sql']:
                plans[a][e['did'],e['tid']]=dict(sql=v['sql'],replace=True)
    table=list(mirror(ds))
    meta=read(HERE.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canon=read(HERE.parent/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    active={k[0] for p in plans.values() for k in p}
    traces={d['did']:d for d in snapshots(ds) if d['did'] in active}
    inputs,jobs=[],set()
    arms=['archive']+[a+'_vote' for a in POLICIES]
    for i,(r,ref) in enumerate(zip(meta,table)):
        did,tid,db=r['did'],r['tid'],r['db']
        if did not in active:
            continue
        assert (did,tid,db)==(ref['did'],ref['tid'],ref['db'])
        base=[c['pred_sql'] for c in chains(traces[did]['turns'][tid])]
        seq={'archive':base}
        for a in POLICIES:
            e=plans[a].get((did,tid))
            seq[a+'_vote']=base+[e['sql']] if e else base
        jobs.update((ds,s,r['gold'],db) for xs in seq.values() for s in xs)
        inputs.append((i,r,seq))
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
    for k in jobs-cache.keys():
        if not k[1]:
            cache[k]=empty
    scored=select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':frozen_system()}},canon)
    by_i={i:s for (i,_,_),s in zip(inputs,scored)}
    tasks=set()
    grades={}
    details={a:Counter() for a in POLICIES}
    rows=[]
    for i,ref in enumerate(table):
        did,tid,db=ref['did'],ref['tid'],ref['db']
        k=did,tid
        if i in by_i:
            r=by_i[i]
            assert r['arms']['archive']['slots']==ref['sqls']
        else:
            r=dict(did=did,tid=tid,db=db,gold=meta[i]['gold'],q=ref['q'],
                   arms=dict.fromkeys(arms,dict(slots=ref['sqls'],chosen=ref['selected'])))
        baseline=ref['selected']
        key=lambda s:('train',ds,db,s,r['gold'])
        grades[key(baseline)]=ref['labels']
        for a in POLICIES:
            chosen=baseline
            output=r['arms'][a+'_vote']
            assert output['slots'][:7]==ref['sqls']
            e=plans[a].get(k)
            if e:
                child=output['slots'][7]
                tasks.add(key(child))
                src=simple(ds,db,e['sql'])
                repaired=simple(ds,db,child)
                base=simple(ds,db,baseline)
                safe=repaired is not None and src is not None and identity(src)==identity(repaired)
                conflict=e['replace']
                if a in ('plain','shared'):
                    # Matching field names on a plausible previous entity is unresolved.
                    conflict=base is not None and repaired is not None and [
                        c.name.lower() for c in project(base)] != [c.name.lower() for c in project(repaired)]
                if safe and conflict and base is not None:
                    chosen=child
                    details[a]['admitted']+=1
            r['arms'][a]=dict(slots=output['slots'],chosen=chosen)
            tasks.update([key(chosen),key(output['chosen'])])
        rows.append(r)
    with ProcessPoolExecutor(6) as pool:
        grades.update(pool.map(score_job,sorted(tasks-grades.keys()),chunksize=2))
    for r,ref in zip(rows,table):
        key=lambda s:('train',ds,r['db'],s,r['gold'])
        r['labels']={a:grades[key(v['chosen'])] for a,v in r['arms'].items()}
        r['coverage']={a:list(ref['correct'])+([grades[key(v['slots'][7])]['ts']] if len(v['slots'])>7 else [])
                       for a,v in r['arms'].items()}
        for a in POLICIES:
            cov=r['coverage'][a]
            if len(cov)>7:
                c=details[a]
                c['produced']+=1
                c['child_ts']+=cov[7]
                c['new_coverage']+=cov[7] and not any(cov[:7])
                c['new_sql']+=r['arms'][a]['slots'][7] not in ref['sqls']
    pairs=[(a,'archive') for a in (*POLICIES,*arms[1:])]+[('local','same'),('local_vote','same_vote'),
                                                           ('shared','plain'),('shared_vote','plain_vote')]
    effects={a+'-'+b:count_pairs(rows,a,b) for a,b in pairs}
    grouped={}
    for r in rows:
        grouped.setdefault(r['did'],[]).append(r)
    known={(x['did'],x['tid']) for x in read(HERE.parent/'e484_ingredient_crossover'/f'plan_{ds}.json')}
    strata={}
    for a in POLICIES:
        ev=plans[a]
        strata[a]=dict(nonterminal=sum(t<len(grouped[d])-1 for d,t in ev),e484_terminal=sum(k in known for k in ev),
                       design_dialog=sum(ds=='cosql' and d=='137' for d,t in ev))
    report=dict(rows=len(rows),dialogs=len(grouped),offspring=details,grounded_routes=len(gp),
                ground_reasons=reasons,strata=strata,effects=effects,
                absolute={a:raw_metrics(rows,[r['labels'][a] for r in rows]) for a in rows[0]['arms']})
    write(HERE/f'report_{ds}.json',report)
    write(HERE/f'paired_{ds}.json',[r for r in rows if r['did'] in active])
    print(ds,details,[(k,v['metrics']['QM-ts'],v['metrics']['IM-ts']) for k,v in effects.items()],flush=True)


if __name__=='__main__':
    run(DS)
