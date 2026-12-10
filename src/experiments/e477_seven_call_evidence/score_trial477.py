"""Use the same repaired candidates, selector and TS fixtures across all arms."""
import argparse
import pickle
import sys
from functools import lru_cache
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from e477_common import DATASETS, EXPS, HERE, ROOT, read, write
from e477_components import population, projection, requested_fields
from field_rescue import rescue
from prune_ancestry import prune
from scalar_consensus import decide as scalar_choice

CLI_ARGS=sys.argv[1:]

sys.path.insert(0,str(EXPS/'e471_repaired_consensus'))
from selection import E,V,submit
from score_trial import comparison,paired_counts,score_job

METRICS=('em','ts','ex')
load_systems=lru_cache(maxsize=1)(E.load_frozen)


def layered(ds,row,selected,system,use_fields):
    groups=defaultdict(list)
    db=row['db']
    for c in row['cands']:
        sql=c['sql']
        execution=system.exq(sql,db)
        if execution is None:
            continue
        shape=population(ds,db,sql)
        group=('rows',shape) if shape else ('execution',execution['sig'])
        groups[group].append(c)
    if not groups:
        return selected
    prev=next((k for k,v in groups.items() if selected['sql'] in [c['sql'] for c in v]),None)
    if prev is None:
        return selected
    group=prev
    maximum=max(map(len,groups.values()))
    leaders=[k for k,v in groups.items() if len(v)==maximum]
    if len(leaders)==1 and maximum>=3 and maximum>len(groups[prev]):
        group=leaders[0]
        selected=system.select(dict(row,cands=groups[group]),prune=False,use_route=False)
    if use_fields and group[0]=='rows':
        fields=requested_fields(row['q'])
        if fields and tuple(sorted(projection(ds,db,selected['sql'])))!=tuple(sorted(fields)):
            matches=[c for c in groups[group] if tuple(sorted(projection(ds,db,c['sql'])))==tuple(sorted(fields))]
            if matches:
                selected=system.select(dict(row,cands=matches),prune=False,use_route=False)
    return selected


def raw_metrics(rows,grades):
    dialogs=defaultdict(list)
    for r,g in zip(rows,grades):
        dialogs[r['did']].append(g)
    return {k:v for m in METRICS for k,v in [
        ('QM-'+m,100*sum(g[m] for g in grades)/len(rows)),
        ('IM-'+m,100*sum(all(g[m] for g in l) for l in dialogs.values())/len(dialogs))]}


def count_pairs(rows,a,b):
    diff=[(r['labels'][a]['ts'],r['labels'][b]['ts']) for r in rows]
    cov=[(any(r['coverage'][a]),any(r['coverage'][b])) for r in rows]
    return dict(metrics=paired_counts(rows,a,b),
                followup_ts=[sum(x>y for r,(x,y) in zip(rows,diff) if r['tid']),
                             sum(x<y for r,(x,y) in zip(rows,diff) if r['tid'])],
                coverage=[sum(x>y for x,y in cov),sum(x<y for x,y in cov)],
                ci=comparison(rows,a,b)['ci'],
                chosen_changes=sum(r['arms'][a]['chosen']!=r['arms'][b]['chosen'] for r in rows),
                cases=[(r['did'],r['tid'],r['db'],x,y) for r,(x,y) in zip(rows,diff) if x!=y])


def score(ds,mode):
    mirror=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    cal=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    cache=pickle.loads((EXPS/'e392_history_factorial'/'candidate_cache.pkl').read_bytes())
    from e477_common import panel
    current=panel(ds) if mode in ('waves','probe','guided','native_b','native_ref','native_ref_history','m3_rescue') else {}
    folder=HERE/('cross_dialogs' if mode in ('cross','cross_full') else f'{mode}_dialogs')
    if mode.startswith('cross'):
        ids=set() if mode=='cross_v2' else set(panel(ds))
        if mode in ('cross_full','cross_v2'):
            routes=read(HERE/f"{'v2' if mode=='cross_v2' else 'train'}_routes_{ds}.json")
            ids|={k.split(':')[0] for k,v in routes.items() if any(x['op']=='component' for x in v.values())}
        generated={did:read(folder/f'{ds}-{did}.json') for did in ids}
    else:
        if mode=='m3_rescue':
            generated={did:{'turns':[{'arms':{'m3':{'sqls':[c['sql'] for c in t['m3']], 'keys':[]},
                                               'm3_rescue':{'sqls':[c['sql'] for c in t['m3']], 'keys':[]}}}
                                     for t in d['turns']]} for did,d in current.items()}
        else:
            generated={did:read(folder/f'{ds}-{did}.json') for did in current}
    use_archive=mode in ('c','c_rescue','prune','scalar','cross_full','cross_v2')
    archived_labels={}
    for r,c,g in zip(mirror,cal,canonical):
        archived_labels[ds,r['db'],g['sql'],r['gold']]=c['base']
    arms={'c':('independent','layered','fields'),'c_rescue':('independent','field_rescue'),'prune':('independent','dedup_now','prune_history'),'scalar':('independent','scalar'),
          'm3_rescue':('independent','m3','m3_rescue'),'waves':('independent','blind','b','d_vote','d'),
          'probe':('independent','d_vote','d'),'guided':('independent','d_vote','d'),'native_b':('independent','native_b'),'native_ref':('independent','native_b'),'native_ref_history':('independent','native_b'),
          'cross':('independent','component','a'),'cross_full':('independent','component'),'cross_v2':('independent','component') }[mode]
    if use_archive:
        import json
        with (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as stream:
            original={(d['did'],t['tid']):[c['pred_sql'] for c in t['arms']['independent']['chains']]
                      for d in map(json.loads,stream) for t in d['turns']}
    jobs=set()
    rows=[]
    for i,(meta,ref) in enumerate(zip(mirror,cal)):
        did,tid,db=meta['did'],meta['tid'],meta['db']
        assert (did,tid)==(ref['did'],ref['tid'])
        if not use_archive and did not in generated:
            continue
        q,gold=meta['q'],meta['gold']
        exp=generated[did]['turns'][tid] if did in generated else None
        data={}
        for a in arms:
            if not exp:
                raw=original[did,tid]
            elif mode.startswith('cross'):
                raw=exp['arms']['native' if a=='independent' else a]['sqls']
            elif a=='independent':
                raw=[c['sql'] for c in current[did]['turns'][tid][a]]
            else:
                arm=exp['arms']['d' if a=='d_vote' else a]
                raw=arm['sqls']
            data[a]=dict(raw=raw,override=exp['arms'][a]['override'] if mode in ('waves','probe','guided') and a=='d' else None)
            if mode not in ('c','c_rescue','prune','scalar'):
                jobs.update((ds,s,gold,db) for s in raw)
        rows.append(dict(index=i,did=did,tid=tid,db=db,q=q,gold=gold,arms=data,
                         gate=exp.get('gate') if exp else None))
    empty=next(v for (d,s,g,b),v in cache.items() if s=='' and not v['error'])
    assert empty['value']['sql']=='' and empty['value']['executions']=={'':None}
    for k in jobs-cache.keys():
        if k[1]=='':
            cache[k]=empty
    missing=sorted(jobs-cache.keys())
    if missing:
        with ProcessPoolExecutor(6,initializer=E.B.init_worker) as pool:
            for key,entry in pool.map(E.job_worker,missing,chunksize=2):
                assert not entry['error'],(key,entry['error'])
                cache[key]=entry
    system=load_systems()[ds]['S']
    labels={('train', *k):v for k,v in archived_labels.items()}
    score_jobs=set()
    for a in arms:
        work=[]
        for r in rows:
            packet=r['arms'][a]
            cands=[]
            for k,s in enumerate(packet['raw']):
                info=cache[ds,s,r['gold'],r['db']]['value']
                for sql,res in info['executions'].items():
                    system._E[r['db'],sql]=res
                cands.append(dict(slot=k,raw=s,sql=info['sql'],r4=info['r4']))
            if mode in ('c','c_rescue','prune','scalar'):
                assert [c['sql'] for c in cands]==cal[r['index']]['sqls']
            work.append(dict(r,cands=cands))
        system.set_ctx(work)
        selector=V.C.Selector(system)
        for r,t in zip(rows,work):
            if t['tid']==0:
                state=None
                prior=None
            selector.index=t['index']
            chosen=selector.choose(t)
            previous=chosen['sql']
            payload=r['arms'][a]
            if a in ('dedup_now','prune_history'):
                chosen=prune(t,chosen,system,prior,a=='prune_history')
            if a=='scalar':
                chosen=scalar_choice(ds,t,chosen,system,prior)
            prior=[c['sql'] for c in t['cands']]
            if a in ('field_rescue','m3_rescue'):
                chosen=rescue(ds,t,chosen,system)
            if a in ('layered','fields'):
                chosen=layered(ds,t,chosen,system,a=='fields')
            if payload['override']:
                chosen=next(c for c in t['cands'] if c['raw']==payload['override'])
                if system.exq(chosen['sql'],t['db']) is None:
                    chosen=next(c for c in t['cands'] if c['sql']==previous)
            if chosen['sql']!=previous:
                selector.ledger[t['did']]=V.C.T.contract(chosen['sql'],t['db'],t['q'])
            path=ROOT/'data'/ds/'database'/t['db']/(t['db']+'.sqlite')
            sql,state,reason=submit(t['q'],chosen['sql'],path,state)
            payload.update(chosen=sql,slot_sql=[c['sql'] for c in t['cands']],override_used=chosen['sql']!=previous)
            if mode in ('c','c_rescue','prune','scalar'):
                archive=cal[t['index']]
                canon=canonical[t['index']]['sql']
                labels['train',ds,t['db'],canon,t['gold']]=archive['base']
                grade_only=[sql]
                if a=='independent':
                    assert sql==canon,(t['did'],t['tid'],sql,canon)
            elif mode in ('cross_full','cross_v2'):
                flags=cal[t['index']]['flags']
                previous_slots=cal[t['index']]['sqls']
                payload['cached_coverage']=[flags[k] if s==previous_slots[k] else None for k,s in enumerate(payload['slot_sql'])]
                grade_only=[sql,*[s for s,flag in zip(payload['slot_sql'],payload['cached_coverage']) if flag is None]]
            else:
                grade_only=[sql,*payload['slot_sql']]
            score_jobs.update(('train',ds,t['db'],s,t['gold']) for s in grade_only)
    with ProcessPoolExecutor(6) as pool:
        labels.update(pool.map(score_job,sorted(score_jobs-labels.keys()),chunksize=2))
    for r in rows:
        r['labels'],r['coverage'],r['slot_labels']={},{},{}
        for a in arms:
            def grade(s):
                return labels['train',ds,r['db'],s,r['gold']]
            v=r['arms'][a]
            r['labels'][a]=grade(v['chosen'])
            r['slot_labels'][a]=[grade(s) for s in v['slot_sql']] if mode in ('waves','probe','guided','native_b','native_ref','native_ref_history','cross','m3_rescue') else None
            if mode in ('cross_full','cross_v2'):
                r['coverage'][a]=[grade(s)['ts'] if flag is None else flag
                                  for s,flag in zip(v['slot_sql'],v['cached_coverage'])]
            elif mode in ('c','c_rescue','prune','scalar'):
                r['coverage'][a]=cal[r['index']]['flags']
            else:
                r['coverage'][a]=[g['ts'] for g in r['slot_labels'][a]]
    pairs=[(a,'independent') for a in arms if a!='independent']
    if mode=='waves':
        pairs += [('b','blind'),('d_vote','blind'),('d','blind'),('d','d_vote'),('d','b')]
    if mode=='m3_rescue':
        pairs += [('m3_rescue','m3')]
    if mode in ('probe','guided'):
        pairs += [('d','d_vote')]
    grades={a:dict(score=raw_metrics(rows,[r['labels'][a] for r in rows]),
                   covered=sum(any(r['coverage'][a]) for r in rows),
                   followup_all_wrong=sum(not any(r['coverage'][a]) for r in rows if r['tid']),
                   override_used=sum(r['arms'][a]['override_used'] for r in rows),
                   slots=[raw_metrics(rows,[r['slot_labels'][a][k] for r in rows]) for k in range(7)] if mode in ('cross','waves','probe','guided','native_b','native_ref','native_ref_history','m3_rescue') else None)
            for a in arms}
    calls={}
    for arm in arms:
        new_count=0
        request_keys=set()
        for obj in generated.values():
            for tid,t in enumerate(obj['turns']):
                if not tid and mode in ('waves','probe','guided','native_b','native_ref','native_ref_history'):
                    continue
                observed=t['arms'].get('d' if arm=='d_vote' else 'native' if arm=='independent' and mode.startswith('cross') else arm,{})
                keys=observed.get('keys',[])
                for key in keys:
                    if key:
                        if mode in ('native_b','native_ref','native_ref_history') and (EXPS/'e476_evolutionary_chains'/'requests'/ds/(key+'.json')).is_file():
                            continue
                        request_keys.add(key)
                        new_count+=1
        calls[arm]=dict(logical=7*len(rows),new_logical=new_count,unique_new=len(request_keys))
    out=dict(dataset=ds,mode=mode,turns=len(rows),dialogs=len({r['did'] for r in rows}),
             gates=Counter(r['gate'] for r in rows if r['tid']),arms=grades,
             comparisons={a+'-'+b:count_pairs(rows,a,b) for a,b in pairs})
    out['calls']=calls if mode not in ('c','c_rescue','prune','scalar') else None
    write(HERE/f'{mode}_paired_{ds}.json',rows)
    write(HERE/f'{mode}_report_{ds}.json',out)
    print('DONE',ds,mode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DATASETS)
    p.add_argument('mode',choices=('c','waves','probe','guided','native_b','native_ref','native_ref_history','cross','cross_full','cross_v2','c_rescue','m3_rescue','prune','scalar'))
    args=p.parse_args(CLI_ARGS)
    score(args.dataset,args.mode)
