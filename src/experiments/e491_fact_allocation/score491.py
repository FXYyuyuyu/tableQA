from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
ARGS=sys.argv[1:]
from generate491 import CATS,MAIN,EXPS,HERE,read,write,mirror,execute
from score487 import ARCHIVE,E,select_rows,frozen_system,score_job,snapshots,chains,sqls

METHODS=['archive',*MAIN,'both','direct_all','agree_public','agree_facts','swap_direct','swap_facts',*CATS,*['own_'+c for c in CATS]]


def prepare(key):
    import sel
    ds,db,s=key
    _,(fixed,r4)=sel._prep_one((s,db))
    path=HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite')
    executions={q:E.execute(q,path,typed=False) for q in {fixed,E.normalize(fixed)}}
    return key,dict(value=dict(sql=fixed,r4=r4,executions=executions),error=None)


def run(ds,expanded=False):
    root=HERE/'expanded' if expanded else HERE
    plans=read(root/f'plan_{ds}.json')
    manifest=read(root/f'outputs_{ds}.json')
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    frozen=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    refs=list(mirror(ds))
    assert len(plans)==len(manifest)==len(refs)==len(meta)
    histories={d['did']:[sqls(chains(t)) for t in d['turns']] for d in snapshots(ds)}
    grouped=defaultdict(list)
    for i,r in enumerate(plans):grouped[r['did']].append(i)
    blocks=list(grouped.values())
    store=root/'blocks'/ds
    store.mkdir(parents=True,exist_ok=True)
    old=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system()
    prepared={(sds,db,raw):v for (sds,raw,g,db),v in old.items() if sds==ds and not v['error']}
    with ProcessPoolExecutor(6) as pool:
        for start in range(0,len(blocks),15):
            outpath=store/f'{start}.json'
            if outpath.exists():continue
            inputs=[]; keys=set(); aux={}; grade={}
            for ids in blocks[start:start+15]:
                for i in ids:
                    r,m,ref=plans[i],meta[i],refs[i]
                    did,tid,db=r['did'],r['tid'],r['db']
                    assert (did,tid,db)==(m['did'],m['tid'],m['db'])
                    raw=histories[did][tid]
                    opts={k:read(HERE/'requests'/ds/f)['sql'] for k,f in manifest[f'{did}/{tid}'].items()}
                    if not tid:opts.update(public=opts['direct'],facts=opts['direct'])
                    aux[i]=opts
                    seq={}
                    agreement={}
                    if r['gate']:
                        lead=execute(ds,db,ref['selected'])[1]
                        sx=execute(ds,db,opts['direct'])
                        for b in ('public','facts'):
                            sy=execute(ds,db,opts[b])
                            agreement['agree_'+b]=(sx[0]=='ok' and sx[1]==sy[1] and sx[1]!=lead)
                    for a in METHODS:
                        q=raw.copy()
                        if a=='direct_all':
                            q.append(opts['direct'])
                            seq[a]=q
                            continue
                        if a.startswith('agree_'):
                            if agreement.get(a):q.extend([opts['direct'],opts[a[6:]]])
                            seq[a]=q
                            continue
                        if r['gate'] and a!='archive':
                            if a.startswith('swap_'):q[3]=opts[a[5:]]
                            elif a=='both':q.extend([opts['direct'],opts['facts']])
                            else:q.append(opts.get(a,opts['facts']))
                        seq[a]=q
                    inputs.append((i,m,seq))
                    keys.update((ds,db,s) for s in [*raw,*opts.values()])
                    g=m['gold']
                    for s,v in zip(ref['sqls'],ref['correct']):grade[('train',ds,db,s,g)]=v
                    grade[('train',ds,db,ref['selected'],g)]=ref['labels']['ts']
            missing=sorted(keys-prepared.keys())
            prepared.update(pool.map(prepare,missing,chunksize=2))
            cache={}; tasks=set(); aux_fixed={}
            for i,m,seq in inputs:
                g,db=m['gold'],m['db']
                for qs in seq.values():
                    for s in qs:cache[ds,s,g,db]=prepared[ds,db,s]
                aux_fixed[i]={k:prepared[ds,db,s]['value']['sql'] for k,s in aux[i].items()}
                tasks.update(('train',ds,db,s,g) for s in aux_fixed[i].values())
            scored=select_rows(ds,inputs,set(),METHODS,cache,{ds:{'S':system}},frozen)
            for row in scored:
                tasks.update(('train',ds,row['db'],v['chosen'],row['gold']) for v in row['arms'].values())
            for k,v in pool.map(score_job,sorted(tasks-grade.keys()),chunksize=2):grade[k]=v['ts']
            result=[]
            for (i,m,_),o in zip(inputs,scored):
                key=lambda s:('train',ds,m['db'],s,m['gold'])
                ref=refs[i];p=plans[i]
                result.append(dict(did=m['did'],tid=m['tid'],db=m['db'],gate=p['gate'],panel='components' in p,
                    q=m['q'],old=ref['correct'],aux={k:grade[key(s)] for k,s in aux_fixed[i].items()},
                    aux_sql=aux_fixed[i],chosen={a:v['chosen'] for a,v in o['arms'].items()},
                    ts={a:grade[key(v['chosen'])] for a,v in o['arms'].items()}))
            write(outpath,result)
            print(ds,'dialogues',min(start+15,len(blocks)),flush=True)
    rows=[r for start in range(0,len(blocks),15) for r in read(store/f'{start}.json')]
    assert len(rows)==len(plans) and len({(r['did'],r['tid']) for r in rows})==len(rows)
    write(root/f'paired_{ds}.json',rows)


if __name__=='__main__':run(ARGS[0],'--expanded' in ARGS)
