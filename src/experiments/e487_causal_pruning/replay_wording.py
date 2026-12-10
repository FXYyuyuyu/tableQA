"""Reuse the primary paired pools; rescore complete dialogues with a verified contradiction."""
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys

ARGS=sys.argv[1:]

from score487 import (ARCHIVE, BASES, E, EXPS, HERE, chains, count_pairs, frozen_system, mirror,
                      observed, read, remove, score_job, select_rows, snapshots, sqls, write)


def replay(ds,design,policy='wording'):
    assert policy in ('wording','symmetric')
    suffix='_'+policy
    folder=HERE if design=='487' else EXPS/'e488_rewrite_replacement'
    primary={(r['did'],r['tid']):r for r in read(folder/f'paired_{ds}.json')}
    table=list(mirror(ds))
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    assert len(meta)==len(table)
    rows=[]
    hits={}
    for r in table:
        key=(r['did'],r['tid'])
        p=primary.get(key)
        arms={a:dict(chosen=p['arms'][a]['chosen'] if p else r['selected']) for a in BASES}
        labels={a:p['labels'][a] if p else r['labels'] for a in BASES}
        coverage={a:p['coverage'][a] if p else r['correct'] for a in BASES}
        for a in BASES:
            if p:
                g=p['gates'][a]
                if policy=='symmetric' and g:
                    from wording487 import symmetric
                    cut=symmetric(p['q'],p['arms'][a]['slots'],g['receiver'])
                else:
                    cut=remove(ds,p['db'],p['arms'][a]['slots'],g,'wording',p['q'])
                if cut:
                    hits.setdefault(key,{})[a]=cut
            b=a+suffix
            arms[b],labels[b],coverage[b]=arms[a],labels[a],coverage[a]
        rows.append(dict(did=r['did'],tid=r['tid'],db=r['db'],arms=arms,labels=labels,coverage=coverage))
    touched={did for did,tid in hits}
    if touched:
        plan=read(folder/f'plan_{ds}.json')
        events=observed(folder,ds,{d:plan[d] for d in touched},design)
        dialogs={d['did']:d for d in snapshots(ds) if d['did'] in touched}
        cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
        empty=next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])
        inputs,jobs=[],set()
        for i,(row,m) in enumerate(zip(rows,meta)):
            did,tid,db=row['did'],row['tid'],m['db']
            assert (did,tid)==(m['did'],m['tid'])
            if did not in touched:
                continue
            base=sqls(chains(dialogs[did]['turns'][tid]))
            t=events.get((did,tid))
            seq={'archive':base}
            for a in BASES:
                raw=base.copy()
                if a!='archive':
                    if design=='487' and t:
                        raw=list(t['arms'][a]['sqls'])
                    if design=='488' and tid>=plan[did]['start']:
                        raw[3]=t['arms'][a]['sql'] if t else ''
                for j in hits.get((did,tid),{}).get(a,[]):
                    raw[j]=''
                seq[a+suffix]=raw
            inputs.append((i,m,seq))
            jobs.update((ds,s,m['gold'],db) for q in seq.values() for s in q)
            cache[ds,'',m['gold'],db]=empty
        canon=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        out=select_rows(ds,inputs,jobs,['archive',*(a+suffix for a in BASES)],cache,{ds:{'S':frozen_system()}},canon)
        fresh=set()
        for (i,m,_),o in zip(inputs,out):
            r=rows[i]
            for a in BASES:
                b=a+suffix
                v=o['arms'][b]
                cut=hits.get((r['did'],r['tid']),{}).get(a,[])
                if not cut:
                    assert v['slots']==primary[r['did'],r['tid']]['arms'][a]['slots']
                r['coverage'][b]=[v and j not in cut for j,v in enumerate(r['coverage'][a])]
                r['arms'][b]=dict(chosen=v['chosen'])
                if v['chosen']!=r['arms'][a]['chosen']:
                    fresh.add(('train',ds,m['db'],v['chosen'],m['gold']))
        with ProcessPoolExecutor(4) as pool:
            labels=dict(pool.map(score_job,sorted(fresh)))
        for i,m,_ in inputs:
            r=rows[i]
            for a in BASES:
                b=a+suffix
                if r['arms'][b]!=r['arms'][a]:
                    r['labels'][b]=labels['train',ds,m['db'],r['arms'][b]['chosen'],m['gold']]
    pairs=[('shared'+suffix,'shared'),('control'+suffix,'control'),('archive'+suffix,'archive'),
           ('shared'+suffix,'archive'),('shared'+suffix,'control'+suffix),('shared'+suffix,'archive'+suffix)]
    def compare(rs):
        return {a+'-'+b:count_pairs(rs,a,b) for a,b in pairs}
    out=dict(hits=[dict(did=d,tid=t,removed=v) for (d,t),v in hits.items()],effects=compare(rows))
    if policy=='symmetric':
        excluded={'candidate_poll','flight_4','flight_company','sakila_1'}
        retained=[r for r in rows if r['db'] not in excluded]
        out['outside_design']=dict(rows=len(retained),dialogs=len({r['did'] for r in retained}),
                                   effects=compare(retained))
    write(folder/f'{policy}_report_{ds}.json',out)
    print('DONE',policy,design,ds,len(hits),flush=True)


if __name__=='__main__':
    replay(*ARGS)
