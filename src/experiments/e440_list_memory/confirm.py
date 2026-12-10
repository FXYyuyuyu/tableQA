"""Independent cross-database confirmation using the same ordinary 8B generator as e436."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import threading

from generate_memory import gen,HERE,PRIOR,LEGACY,legacy_generator
from list_state import COUNT,REDISPLAY,REUSE,SORT,NEW_OP,update

OUT=HERE/'confirmation'
LOCKS=[threading.Lock() for _ in range(97)]


def relevant(q):
    q=q.split('|')[-1].strip()
    return bool(COUNT.fullmatch(q) or (SORT.search(q) and not NEW_OP.search(q)) or (REUSE.search(q) and REDISPLAY.fullmatch(q)))


def select(ds,excluded):
    raw=gen.read(gen.ROOT/'data'/ds/'train.json')
    nonempty=[i for i,d in enumerate(raw) if d['interaction']]
    skip={nonempty[i] for i in gen.read(gen.EXPS/gen.MIRRORS[ds])}
    for folder in ('e420_exclusion_transfer','e422_observed_exclusion/new_panel','e427_previous_result','e428_result_metadata','e436_display_history','e437_sort_contract'):
        skip.update(r['did'] for r in gen.read(gen.EXPS/folder/f'panel_{ds}.json'))
    skip.update(r['did'] for r in gen.read(PRIOR/f'panel_fresh_{ds}.json'))
    for pair in gen.read(gen.EXPS/'e415_paired_scope'/f'pairs_{ds}.json'):
        skip.update(d for d,_ in pair['ends'])
    candidates=[]
    census=Counter()
    returns=[]
    for i,d in enumerate(raw):
        qs=[t['utterance'] for t in d['interaction']]
        db=d['database_id']
        for j,q in enumerate(qs[1:],1):
            if COUNT.fullmatch(q.split('|')[-1].strip()):
                census['explicit_counts']+=1
                if j+1<len(qs):
                    census['counts_with_followup']+=1
                    nextq=qs[j+1].split('|')[-1].strip()
                    if REUSE.search(nextq) and (REDISPLAY.fullmatch(nextq) or (SORT.search(nextq) and not NEW_OP.search(nextq))):
                        returns.append(dict(did=i,tid=j+1,db=db,q=nextq))
        if i not in skip and db not in excluded and any(map(relevant,qs[1:])):
            candidates.append(dict(did=i,db=db,qs=qs))
    counts=Counter()
    selected=[]
    for d in sorted(candidates,key=lambda x:gen.digest(['e440-confirm',ds,x['did']])):
        if counts[d['db']]<4:
            selected.append(d)
            counts[d['db']]+=1
        if len(selected)==100:
            break
    gen.write(OUT/f'census_{ds}.json',dict(census,returns=returns))
    return selected


def generate(job,transform=update,reuse=None):
    ds,d,header,schema=job
    did,db,qs=d['did'],d['db'],d['qs']
    path=gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    last=dict.fromkeys(('plain','nearest','closed'),'')
    memory=None
    rows=[]
    for j,q in enumerate(qs):
        arms={}
        for arm in ('plain','local','nearest','closed'):
            prev=last['plain' if arm=='local' else arm]
            body=header
            if j:
                body+=legacy_generator.transcript(qs[:j])+'\nPredicted SQL for preceding question:\n'+(prev or '(unavailable)')+'\n'
            body+=f'User {j+1}: '+q
            key=gen.digest([legacy_generator.PLAIN,body])
            with LOCKS[int(key[:6],16)%len(LOCKS)]:
                source=(reuse/'answers'/(key+'.json')) if reuse else None
                if source is None or not source.exists():
                    legacy_generator.generate((key,legacy_generator.PLAIN,body))
                    source=OUT/'answers'/(key+'.json')
                packet=gen.read(source)
                assert packet['input']==[legacy_generator.PLAIN,body]
            raw=packet['sql']
            sql,why,anchor=raw,'ordinary',None
            if arm!='plain':
                sql,why,carry,anchor=transform(q,raw,prev,memory if arm=='closed' else None,j,schema,path,arm=='closed')
                if arm=='closed':
                    memory=carry
            arms[arm]=dict(sql=sql,prev=prev,direct=[key],plan=None,reason=why,origin='list',anchor_turn=anchor)
        last={a:v['sql'] for a,v in arms.items()}
        rows.append(dict(did=did,tid=j,db=db,q=q,arms=arms))
    gen.write(OUT/'dialogs'/f'confirm-{ds}-{did}.json',rows)


def main(folder=None,transform=update,additional_excluded=(),reuse=None,replay=None):
    global OUT
    if folder is not None:
        OUT=folder
    for part in ('answers','dialogs'):
        (OUT/part).mkdir(parents=True,exist_ok=True)
    legacy_generator.OUT=OUT
    excluded={d['db'] for ds in gen.RUNS for d in gen.read(LEGACY/f'panel_{ds}.json')}
    excluded.update(additional_excluded)
    for ds in gen.RUNS:
        panel=gen.read(replay/f'panel_confirm_{ds}.json') if replay else select(ds,excluded)
        gen.write(OUT/f'panel_confirm_{ds}.json',panel)
        metas={d['db_id']:d for d in gen.read(gen.ROOT/'data'/ds/'tables.json')}
        jobs=[]
        for d in panel:
            db=d['db']
            m=metas[db]
            header='SQLite schema:\n'+legacy_generator.schema(ds,db)[0]+'\nForeign keys: '+legacy_generator.layout(m)+'\n'
            cols=defaultdict(list)
            for i,c in m['column_names_original']:
                if i>=0:
                    cols[m['table_names_original'][i].lower()].append(c)
            jobs.append((ds,d,header,cols))
        print(ds,len(panel),len({r['db'] for r in panel}),sum(len(r['qs']) for r in panel),flush=True)
        with ThreadPoolExecutor(22) as pool:
            from functools import partial
            list(pool.map(partial(generate,transform=transform,reuse=reuse),jobs))


if __name__=='__main__':
    main()
