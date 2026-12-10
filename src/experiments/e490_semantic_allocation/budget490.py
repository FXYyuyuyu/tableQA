"""Measure the cost of starting a dialogue with seven slots and then keeping four or five."""
import sys
ARGS=sys.argv[1:]
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from generate490 import HERE,EXPS,ARCHIVE,read,write,material,snapshots,chains,sqls,execute,empty_packet,frozen_system,select_rows
from score487 import score_job


def run(ds):
    plan=read(HERE/f'plan_{ds}.json')
    full=read(HERE/f'full_{ds}.json')
    paired={(r['did'],r['tid']):r for r in full['rows']}
    dbs={r['db'] for r in plan['rows']}
    meta,idx=material(ds)
    training=[r for r in read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json') if meta[idx[r['did'],r['tid']]]['db'] not in dbs]
    core=plan['core']
    free=[j for j in range(7) if j not in core]
    def value(j):
        covered=sum(any(r['flags'][k] for k in [j,*core]) for r in training)
        samewrong=sum(not r['flags'][j] and not r['flags'][k] for r in training for k in core)
        return covered,-samewrong
    fifth=max(free,key=value)
    receiver=next(k for k in free if k!=fifth)
    arms=['archive','seed4','five','five_aux','seed5','seed5_aux']
    inputs,jobs=[],set()
    calls=Counter()
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    active={r['did'] for r in plan['rows']}
    for d in snapshots(ds):
        did,db=d['did'],d['db']
        if did not in active:continue
        for tid,t in enumerate(d['turns']):
            i=idx[did,tid];m=meta[i];empty_packet(cache,ds,m)
            raw=sqls(chains(t));seq={}
            for a in arms:
                if a=='archive' or (tid==0 and a.startswith('seed')):
                    seq[a]=raw
                    calls[a]+=7
                    continue
                keep=core if a=='seed4' else [*core,fifth]
                calls[a]+=len(keep)
                qs=[s if k in keep else '' for k,s in enumerate(raw)]
                sigs=Counter(sig for j in keep for status,sig,_ in [execute(ds,db,qs[j])] if status=='ok')
                if tid and (a=='seed4' or a.endswith('_aux')) and max(sigs.values(),default=0)<3:
                    path=paired[did,tid]['requests']['thin_direct_direct']
                    qs[free[0] if a=='seed4' else receiver]=read(HERE/'requests'/ds/path)['sql']
                    calls[a]+=1
                seq[a]=qs
            inputs.append((i,m,seq))
            jobs.update((ds,s,m['gold'],db) for qs in seq.values() for s in qs)
    out=select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':frozen_system()}},read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json'))
    tasks={('train',ds,r['db'],v['chosen'],r['gold']) for r in out for v in r['arms'].values()}
    with ProcessPoolExecutor(4) as pool: grades=dict(pool.map(score_job,sorted(tasks)))
    for r in out:
        r['ts']={a:grades['train',ds,r['db'],v['chosen'],r['gold']]['ts'] for a,v in r['arms'].items()}
    summary={}
    for a in arms:
        diffs={}
        for b in ['archive','five','seed5']:
            turns=[(r['ts'][a],r['ts'][b]) for r in out]
            dialogs=[tuple(all(r['ts'][k] for r in out if r['did']==d) for k in (a,b)) for d in active]
            diffs[b]=[[sum(x>y for x,y in vs),sum(x<y for x,y in vs)] for vs in (turns,dialogs)]
        summary[a]=dict(calls=calls[a],comparisons=diffs)
    write(HERE/f'budget_{ds}.json',dict(extra_slot=fifth+1,summary=summary,rows=[dict(did=r['did'],tid=r['tid'],ts=r['ts']) for r in out]))


if __name__=='__main__':run(ARGS[0])
