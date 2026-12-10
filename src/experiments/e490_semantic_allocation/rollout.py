"""Advance public submissions for two seven-call-capped policies until each dialogue ends."""
import sys
ARGS=sys.argv[1:]
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import pickle
import re
import httpx

from generate490 import (HERE,EXPS,ARCHIVE,material,read,write,snapshots,chains,sqls,empty_packet,
                   frozen_system,select_rows,request_arm,execute,waves,field)
from score487 import score_job


def run(ds):
    plan=read(HERE/f'plan_{ds}.json')
    outputs=read(HERE/f'outputs_{ds}.json')
    core=plan['core']
    free=[j for j in range(7) if j not in core]
    rows={d['did']:d for d in snapshots(ds) if d['did'] in outputs}
    meta,idx=material(ds)
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system()
    canon=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    variants={'scheduled':['think','components','tags'],'plain':['think','direct','public'],'thin':['think'],'thin_direct':['direct'],
              'one_fact':['think','direct','facts'],'one_component':['think','direct','components'],
              'one_tag':['think','direct','tags'],'self_component':['think','direct','self_component']}
    arms=['archive','core',*variants]
    events={}
    public={}
    requests=HERE/'requests'/ds
    total=Counter()
    with httpx.Client(timeout=600,trust_env=False) as client, ThreadPoolExecutor(12) as pool:
        for tid in range(max(len(d['turns']) for d in rows.values())):
            work=[]
            for did,d in rows.items():
                if len(d['turns'])<=tid:continue
                db=d['db']; trace=chains(d['turns'][tid]); raw=sqls(trace)
                four=[s if j in core else '' for j,s in enumerate(raw)]
                seq={a:(raw if a=='archive' else four.copy()) for a in arms}
                sigs=Counter(sig for j in core for status,sig,_ in [execute(ds,db,raw[j])] if status=='ok')
                gate=bool(tid and max(sigs.values(),default=0)<3)
                events[did,tid]=dict(seq=seq,gate=gate,req={})
                for a in arms:total[a]+=7 if a=='archive' else 4
                if not gate:continue
                prev=chains(d['turns'][tid-1])
                repaired=last[did]['arms']['core']['slots']
                categories={}
                for cat in waves.CLAUSES:
                    import json
                    vals=Counter(json.dumps(st[cat]) for j in core for st in [waves.structure(repaired[j])] if st.get(cat))
                    categories[cat]=dict(consensus=[json.loads(k) for k,v in vals.items() if v>=3],
                                         alternatives=[json.loads(k) for k,v in vals.items() if v<3])
                tags=Counter(tag.strip() for j in core for tag in [field(prev[j],'OPERATION')] if tag and re.fullmatch(r'[A-Z_]{2,25}',tag.strip()))
                for a,names in variants.items():
                    total[a]+=len(names)
                    prior=public[did,a]
                    fact=waves.packet(ds,db,prior)
                    r=dict(did=did,db=db,questions=[chains(t)[0]['question'] for t in d['turns'][:tid+1]],
                           public=prior,facts={k:v for k,v in fact.items() if k!='sql'},components=categories,tags=dict(tags))
                    if a=='self_component':
                        own=waves.structure(prior)
                        r['components']={k:dict(consensus=[own[k]] if own.get(k) else [],alternatives=[]) for k in waves.CLAUSES}
                    for j,n in zip(free,names):
                        if tid==1 and n!='self_component':
                            path=outputs[did][n]
                            seq[a][j]=read(requests/path)['sql']
                            events[did,tid]['req'][a,n]=path
                        else:
                            work.append((did,a,j,n,r))
            # Deduplicate identical per-turn question-only requests before parallel dispatch.
            groups={}
            for did,a,j,n,r in work:
                key=(did,n,r['public'] if n not in ('think','direct') else '')
                groups.setdefault(key,[]).append((a,j,r))
            def dispatch(item):
                (did,n,_),entries=item
                _,_,path=request_arm(client,ds,requests,{},entries[0][2],n)
                return did,n,entries,path
            for did,n,entries,path in pool.map(dispatch,groups.items()):
                for a,j,r in entries:
                    events[did,tid]['seq'][a][j]=read(requests/path)['sql']
                    events[did,tid]['req'][a,n]=path
            inputs=[];jobs=set()
            for (did,t),event in sorted(events.items(),key=lambda o:idx[o[0]]):
                i=idx[did,t];m=meta[i];empty_packet(cache,ds,m)
                inputs.append((i,m,event['seq']))
                jobs.update((ds,s,m['gold'],m['db']) for qs in event['seq'].values() for s in qs)
            scored=select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':system}},canon)
            last={r['did']:r for r in scored if r['tid']==tid}
            for did,row in last.items():
                for a in variants:public[did,a]=row['arms'][a]['chosen']
            print(ds,'turn',tid+1,'active',len(last),flush=True)
    tasks={('train',ds,r['db'],v['chosen'],r['gold']) for r in scored for v in r['arms'].values()}
    with ProcessPoolExecutor(4) as pool: grades=dict(pool.map(score_job,sorted(tasks)))
    summary={}
    for a in arms:
        for r in scored:
            r.setdefault('ts',{})[a]=grades['train',ds,r['db'],r['arms'][a]['chosen'],r['gold']]['ts']
    for a in arms:
        diffs={}
        for b in ['archive','core','plain']:
            flags=[(r['ts'][a],r['ts'][b]) for r in scored]
            dialogs=[tuple(all(r['ts'][arm] for r in scored if r['did']==did) for arm in (a,b)) for did in rows]
            diffs[b]=[[sum(x>y for x,y in vs),sum(x<y for x,y in vs)] for vs in (flags,dialogs)]
        summary[a]=dict(calls=total[a],comparisons=diffs)
    prefix=read(HERE/f'paired_{ds}.json')
    for r in prefix:
        for arm,src in [('plain','scheduled_plain'),('scheduled','scheduled')]:
            second=next(o for o in scored if o['did']==r['did'] and o['tid']==1)
            assert second['arms'][arm]['chosen']==r['arms'][src]['chosen']
    write(HERE/f'full_{ds}.json',dict(rounds=len(scored),triggers=sum(e['gate'] for e in events.values()),summary=summary,
          rows=[dict(did=r['did'],tid=r['tid'],ts=r['ts'],submitted={a:v['chosen'] for a,v in r['arms'].items()},
                     requests={a+'_'+n:v for (a,n),v in events[r['did'],r['tid']]['req'].items()}) for r in scored]))


if __name__=='__main__':run(ARGS[0])
