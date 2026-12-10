import sys
ARGS=sys.argv[1:]
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import pickle

from generate490 import HERE, EXPS, ARCHIVE, material, read, write, snapshots, chains, sqls, empty_packet
from score487 import select_rows, frozen_system, score_job


def score(ds,extended=False):
    plan=read(HERE/f'plan_{ds}.json')
    outputs=read(HERE/f'outputs_{ds}.json')
    if extended:
        extra=read(HERE/f'extra_outputs_{ds}.json')
        for did,v in extra.items():outputs[did].update(v)
    meta,idx=material(ds)
    dialogs={d['did']:d for d in snapshots(ds) if d['did'] in outputs}
    core=plan['core']
    free=[j for j in range(7) if j not in core]
    names=list(next(iter(outputs.values())))
    combos={'axis_a':['a1','a2'],'axis_b':['b1','b2'],'hedge':['a1','b2'],
            'scheduled':['think','components','tags'],'scheduled_plain':['think','direct','public']}
    swaps={f'swap_{n}':n for n in ('direct','think','semantic')}
    methods=['archive','core',*names,*combos,*swaps,'both_pairs8']
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system()
    inputs,jobs=[],set()
    calls=Counter()
    for r in plan['rows']:
        did=r['did']
        aux={a:read(HERE/'requests'/ds/path)['sql'] for a,path in outputs[did].items()}
        for tid in (0,1):
            i=idx[did,tid]
            m=meta[i]
            raw=sqls(chains(dialogs[did]['turns'][tid]))
            four=[s if j in core else '' for j,s in enumerate(raw)]
            seq={}
            for a in methods:
                qs=raw.copy() if a=='archive' or a in swaps else four.copy()
                calls[a]+=7 if a=='archive' or a in swaps else 4
                if not tid and a=='lite' and 0 not in core:
                    calls[a]+=1
                if tid and a in swaps:
                    qs[free[0]]=aux[swaps[a]]
                elif tid and a=='both_pairs8':
                    for j,n in zip(free,['a1','a2','b1']):
                        qs[j]=aux[n]
                    qs.append(aux['b2'])
                    calls[a]+=4
                elif tid and a not in ('archive','core') and (a not in ('scheduled','scheduled_plain') or r['gate']):
                    added=combos.get(a,[a])
                    calls[a]+=len(added)
                    for j,n in zip(free,added):
                        qs[j]=aux[n]
                seq[a]=qs
            inputs.append((i,m,seq))
            empty_packet(cache,ds,m)
            jobs.update((ds,s,m['gold'],m['db']) for qs in seq.values() for s in qs)
    canon=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    outs=select_rows(ds,inputs,jobs,methods,cache,{ds:{'S':system}},canon)
    tasks={( 'train',ds,r['db'],s,r['gold']) for r in outs for v in r['arms'].values() for s in [v['chosen'],*v['slots']] if s}
    with ProcessPoolExecutor(5) as pool:
        labels=dict(pool.map(score_job,sorted(tasks),chunksize=3))
    pairs=[]
    for p,first,follow in zip(plan['rows'],outs[::2],outs[1::2]):
        assert first['did']==p['did']==follow['did']
        assert first['arms']['core']['chosen']==p['public']
        def ts(r,s):
            return bool(s and labels['train',ds,r['db'],s,r['gold']]['ts'])
        arms={}
        for a in methods:
            v=follow['arms'][a]
            flags=[ts(follow,s) for s in v['slots']]
            ok=ts(follow,v['chosen'])
            arms[a]=dict(turn=ok,first=ts(first,first['arms'][a]['chosen']),covered=any(flags),slots=flags,
                         chosen=v['chosen'],repaired=v['slots'],prefix=ok and ts(first,first['arms'][a]['chosen']))
        pairs.append(dict(did=p['did'],db=p['db'],gate=p['gate'],arms=arms))
    def effect(a,b,key):
        values=[(r['arms'][a][key],r['arms'][b][key]) for r in pairs]
        return [sum(x>y for x,y in values),sum(x<y for x,y in values)]
    out={}
    for a in methods:
        out[a]=dict(calls=calls[a],against={b:{k:effect(a,b,k) for k in ('first','turn','prefix','covered')}
                         for b in ('archive','core','direct','think','public','facts','scheduled_plain',*(['think_public','think_facts'] if extended else []))})
        if a in names:
            out[a]['aux_correct']=sum(r['arms'][a]['slots'][free[0]] for r in pairs)
            out[a]['aux_correct_seven_missed']=sum(r['arms'][a]['slots'][free[0]] and not r['arms']['archive']['covered'] for r in pairs)
    write(HERE/(('extra_paired_' if extended else 'paired_')+ds+'.json'),pairs)
    write(HERE/(('extra_report_' if extended else 'report_')+ds+'.json'),out)


if __name__=='__main__':
    score(ARGS[0],'--extended' in ARGS)
