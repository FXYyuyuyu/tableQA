"""Replay pruning with stable slot identities, then score all full dialogues."""
import fcntl
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from run487 import HERE, chains, execute, gate, read, receiver, snapshots, sqls, write
ARGS=sys.argv[1:]
from score482 import ARCHIVE, E, count_pairs, frozen_system, raw_metrics, score_job, select_rows
from common479 import mirror
from prune_ancestry import shape

BASES=('archive','control','shared')
CUTS=('one','two','strong','probe')
EXPS=HERE.parent


def remove(ds,db,queries,g,mode,question):
    if not g or mode is None:
        return []
    k,src,op=g['receiver'],g['source'],g['opposition']
    signature=lambda j:execute(ds,db,queries[j])[1]
    target=signature(src)
    if target is None or signature(k)!=target:
        return []
    opposite=signature(op[0])
    if opposite is None or opposite==target or any(signature(j)!=opposite for j in op):
        return []
    if mode=='wording':
        from wording487 import retract
        return retract(question,queries,src,k,op)
    if mode=='probe':
        from probe487 import outliers
        return list(outliers(ds,db,tuple(queries),src,k,tuple(op)))
    duplicates=[]
    seen=set()
    for j in sorted(op):
        s=shape(queries[j])
        if s is not None and s in seen:
            duplicates.append(j)
        seen.add(s)
    priority=sorted(duplicates,reverse=True)
    if mode=='strong':
        priority += [j for j in sorted(op,reverse=True) if j not in priority and j!=min(op)]
    return priority[:min(1 if mode=='one' else 2,len(op)-1)]


def observed(folder,ds,plan,design):
    events={}
    for did,start in plan.items():
        if start is None:
            continue
        x=read(folder/'dialogs'/f'{ds}-{did}.json')
        assert x['did']==did
        ts=[t['tid'] for t in x['turns']]
        if design=='488':
            assert ts==[r['tid'] for r in start['rows']]
        else:
            assert ts==list(range(start,start+len(ts)))
        for t in x['turns']:
            events[did,t['tid']]=t
    return events


def build(ds,design):
    folder=HERE if design=='487' else EXPS/'e488_rewrite_replacement'
    plan=read(folder/f'plan_{ds}.json')
    active={d for d,v in plan.items() if v is not None}
    events=observed(folder,ds,plan,design)
    table=list(mirror(ds))
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canon=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    trace={d['did']:d for d in snapshots(ds) if d['did'] in active}
    if design=='487':
        assert all((did,t) in events for did in active for t in range(plan[did],len(trace[did]['turns'])))
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    empty=next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])
    inputs,jobs,annotations=[],set(),{}
    armnames=[a for b in BASES for a in (b,*(b+'_'+c for c in CUTS))]
    if design=='488':
        armnames+=['six','control_add8','shared_add8']
    for i,(r,ref) in enumerate(zip(meta,table)):
        did,tid,db=r['did'],r['tid'],r['db']
        assert (did,tid,db)==(ref['did'],ref['tid'],ref['db'])
        if did not in active:
            continue
        t=events.get((did,tid))
        raw=sqls(chains(trace[did]['turns'][tid]))
        seq={a:list(raw) for a in armnames}
        gs=dict.fromkeys(BASES)
        if design=='487' and t:
            k=receiver(ds,did,tid)
            six=list(raw)
            six[k]=None
            gs['archive']=gate(ds,db,six,k)
            for b in ('control','shared'):
                v=t['arms'][b]
                seq[b]=v['sqls']
                gs[b]=v['gate']
                assert all(seq[b][j]==raw[j] for j in (1,2,3,4,5))
        if design=='488' and tid>=plan[did]['start']:
            seq['six'][3]=''
            for b in ('control','shared'):
                seq[b][3]=t['arms'][b]['sql'] if t else ''
                if t:
                    seq[b+'_add8'].append(t['arms'][b]['sql'])
            if t:
                gs=dict.fromkeys(BASES,t['gate'])
        annotations[i]=dict(gates=gs,drop={},terminal=tid==len(trace[did]['turns'])-1)
        jobs.add((ds,'',r['gold'],db))
        jobs.update((ds,s,r['gold'],db) for pool in seq.values() for s in pool)
        inputs.append((i,r,seq))
    for k in jobs-cache.keys():
        if not k[1]:
            cache[k]=empty
    missing=sorted(jobs-cache.keys())
    print('prepare',design,ds,len(missing),flush=True)
    system=frozen_system()
    if missing:
        # Import the frozen repair stack before starting its per-candidate timer.
        # Its one-time training-schema initialization can exceed a query's limit.
        packet_file=folder/f'.prepared_{ds}.pkl'
        packets=pickle.loads(packet_file.read_bytes()) if packet_file.exists() else {}
        with ProcessPoolExecutor(6,initializer=E.B.init_worker) as pool:
            failures=[]
            for k,v in pool.map(E.job_worker,[k for k in missing if k not in packets],chunksize=1):
                if v['error']:
                    failures.append((k,v['error']))
                else:
                    packets[k]=v
        tmp=packet_file.with_suffix('.tmp')
        tmp.write_bytes(pickle.dumps(packets))
        tmp.replace(packet_file)
        assert not failures,failures[:2]
        cache.update(packets)
    for i,r,seq in inputs:
        for b in BASES:
            qs=seq[b]
            repaired=[cache[ds,s,r['gold'],r['db']]['value']['sql'] for s in qs]
            for c in CUTS:
                a=b+'_'+c
                cut=remove(ds,r['db'],repaired,annotations[i]['gates'][b],c,r['q'])
                seq[a]=[s if j not in cut else '' for j,s in enumerate(qs)]
                if cut:
                    annotations[i]['drop'][a]=cut
    scored=select_rows(ds,inputs,jobs,armnames,cache,{ds:{'S':system}},canon)
    rows_by_i={i:r for (i,_,_),r in zip(inputs,scored)}
    tasks,grades=set(),{}
    for i,r in rows_by_i.items():
        ref=table[i]
        assert r['arms']['archive']==dict(chosen=ref['selected'],slots=ref['sqls'])
        key=lambda s:('train',ds,r['db'],s,r['gold'])
        grades[key(ref['selected'])]=ref['labels']
        for v in r['arms'].values():
            tasks.add(key(v['chosen']))
            tasks.update(key(s) for j,s in enumerate(v['slots']) if s and (j>=7 or s!=ref['sqls'][j]))
    with ProcessPoolExecutor(6) as pool:
        grades.update(pool.map(score_job,sorted(tasks-grades.keys()),chunksize=2))
    rows=[]
    ctl=Counter()
    for i,ref in enumerate(table):
        if i not in rows_by_i:
            r=dict(did=ref['did'],tid=ref['tid'],db=ref['db'],arms=dict.fromkeys(armnames,dict(chosen=ref['selected'])),
                   labels=dict.fromkeys(armnames,ref['labels']),coverage=dict.fromkeys(armnames,ref['correct']))
        else:
            r=rows_by_i[i]
            key=lambda s:('train',ds,r['db'],s,r['gold'])
            r['labels']={a:grades[key(v['chosen'])] for a,v in r['arms'].items()}
            r['coverage']={a:[ref['correct'][j] if j<7 and s==ref['sqls'][j] else bool(s) and grades[key(s)]['ts']
                              for j,s in enumerate(v['slots'])] for a,v in r['arms'].items()}
            r.update(annotations[i])
            for a,indices in r['drop'].items():
                b=a.split('_')[0]
                ctl[a+'.turns']+=1
                ctl[a+'.right']+=sum(r['coverage'][b][j] for j in indices)
                ctl[a+'.wrong']+=sum(not r['coverage'][b][j] for j in indices)
        rows.append(r)
    assert len(rows)==len(table)
    pairs={('shared','control'),('control','archive'),('shared','archive')}
    for c in CUTS:
        pairs.update([(b+'_'+c,b) for b in BASES]+[('shared_'+c,'archive'),('shared_'+c,'control_'+c),
                     ('shared_'+c,'control'),('shared_'+c,'archive_'+c)])
    if design=='488':
        pairs.update([('six','archive'),('shared','six'),('control','six'),('shared_add8','control_add8'),
                      ('shared_add8','archive'),('control_add8','archive'),('shared','shared_add8')])
    effects={a+'-'+b:count_pairs(rows,a,b) for a,b in sorted(pairs)}
    lengths=Counter(r['did'] for r in rows)
    strata={}
    target_counts={b:Counter() for b in BASES}
    for r in rows:
        for b,g in r.get('gates',{}).items():
            if g:
                x=target_counts[b]
                x['trigger']+=1
                x['interior']+=r['tid']<lengths[r['did']]-1
                x['receiver_ts']+=r['coverage'][b][g['receiver']]
    for a in ['shared',*('shared_'+c for c in CUTS)]:
        strata[a]={}
        for name,condition in [('interior',lambda r:r['tid']<lengths[r['did']]-1),('terminal',lambda r:r['tid']==lengths[r['did']]-1)]:
            for b in ('control','archive'):
                subset=[(r['labels'][a]['ts'],r['labels'][b]['ts']) for r in rows if condition(r)]
                strata[a][name+'-'+b]=[sum(x>y for x,y in subset),sum(x<y for x,y in subset)]
    report=dict(rows=len(rows),dialogues=len(lengths),active_dialogues=len(active),trigger=target_counts,removed=ctl,
                coverage={a:sum(any(r['coverage'][a]) for r in rows) for a in armnames},strata=strata,
                absolute={a:raw_metrics(rows,[r['labels'][a] for r in rows]) for a in armnames},effects=effects)
    if design=='488':
        stopped=sum(lengths[d]-plan[d]['start'] for d in active)
        report['p4_suppressed_turns']=stopped
        report['mean_calls']=7-(stopped-target_counts['shared']['trigger'])/len(rows)
    write(folder/f'report_{ds}.json',report)
    write(folder/f'paired_{ds}.json',list(rows_by_i.values()))
    print('DONE',design,ds,[(k,v['metrics']['QM-ts'],v['metrics']['IM-ts']) for k,v in effects.items() if k in
            ('shared-archive','shared-control','shared_one-archive','shared_two-archive','shared_strong-archive')],flush=True)


if __name__=='__main__':
    ds,design=ARGS
    folder=HERE if design=='487' else EXPS/'e488_rewrite_replacement'
    with (folder/f'.score_{ds}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all((folder/f'{name}_{ds}.json').is_file() for name in ('report','paired')):
            build(ds,design)
