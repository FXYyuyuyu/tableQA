"""Pair every terminal intervention with the same-service native control."""
import argparse
import hashlib
import math
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from common479 import DATASETS,EXPS,HERE,groups,mirror,signature,read,snapshots,write

CLI_ARGS=sys.argv[1:]
sys.path.insert(0,str(EXPS/'e477_seven_call_evidence'))
from score_trial477 import count_pairs,raw_metrics,load_systems
sys.path.insert(0,str(EXPS/'e471_repaired_consensus'))
from selection import select_rows
from score_trial import score_job

ARMS=('archive','control','conditions','results','runner_conditions','runner_results')
RECEIVERS=(0,6)
REAL=ARMS[1:4]


def runner_slot(ds,did,tid):
    flip=hashlib.sha256(f'e479/{ds}/{did}/{tid}'.encode()).digest()[0]%2
    return RECEIVERS[1-flip]


def score(ds,systems,candidate_cache):
    cases=read(HERE/f'terminal_cases_{ds}.json')
    observed={c['did']:read(HERE/'terminal_dialogs'/f"{ds}-{c['did']}.json") for c in cases}
    by_id={c['did']:c for c in cases}
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    table=list(mirror(ds))
    selected={d['did']:d for d in snapshots(ds) if d['did'] in by_id}
    inputs,jobs=[],set()
    requests={a:Counter() for a in REAL}
    retained_archive_fallbacks=0
    for i,r in enumerate(meta):
        did,j,db=(r[k] for k in ('did','tid','db'))
        if did not in selected:
            continue
        d=selected[did]
        traces=d['turns'][j]['arms']['independent']['chains']
        control=[c['pred_sql'] for c in traces]
        assert len(control)==7 and all(c['question']==r['q'] for c in traces)
        target=by_id[did]['tid']==j
        retained_archive_fallbacks+=sum(bool(t['requests'][0].get('direct_fallback')) for k,t in enumerate(traces)
                                        if not (target and k in RECEIVERS))
        seq={a:list(control) for a in ARMS}
        if target:
            obj=observed[did]
            assert obj['db']==db and obj['tid']==j and len(d['turns'])==j+1
            for a in REAL:
                v=obj['arms'][a]
                assert len(v['sqls'])==7 and set(map(int,v['keys']))==set(RECEIVERS)
                assert all(s==t for k,(s,t) in enumerate(zip(v['sqls'],control)) if k not in RECEIVERS)
                seq[a]=v['sqls']
                requests[a].update(v['keys'].values())
            slot=runner_slot(ds,did,j)
            for a in ('conditions','results'):
                mixed=seq['control'].copy()
                mixed[slot]=seq[a][slot]
                seq['runner_'+a]=mixed
        inputs.append((i,r,seq))
        jobs.update((ds,s,r['gold'],db) for a in ARMS for s in seq[a])
    empty=next(v for (_,s,_,_),v in candidate_cache.items() if s=='' and not v['error'])
    assert empty['value']['sql']=='' and empty['value']['executions']=={'':None}
    for k in jobs-candidate_cache.keys():
        if k[1]=='':
            candidate_cache[k]=empty
    scored=select_rows(ds,inputs,jobs,ARMS,candidate_cache,systems,canonical)
    by_index={i:r for (i,_,_),r in zip(inputs,scored)}
    labels={}
    tasks=set()
    for i,row in by_index.items():
        ref=table[i]
        g=(ds,row['db'],row['gold'])
        assert row['arms']['archive']['slots']==ref['sqls'] and row['arms']['archive']['chosen']==ref['selected']
        key=lambda s:('train',g[0],g[1],s,g[2])
        labels[key(ref['selected'])]=ref['labels']
        for a in ARMS:
            v=row['arms'][a]
            tasks.add(key(v['chosen']))
            tasks.update(key(s) for j,s in enumerate(v['slots']) if s!=ref['sqls'][j])
    with ProcessPoolExecutor(6) as pool:
        labels.update(pool.map(score_job,sorted(tasks-labels.keys()),chunksize=2))
    all_rows=[]
    for i,r in enumerate(table):
        meta_row=meta[i]
        if i not in by_index:
            y=dict(r,arms={a:dict(chosen=r['selected'],slots=r['sqls']) for a in ARMS},
                   labels={a:r['labels'] for a in ARMS},coverage={a:r['correct'] for a in ARMS},target=False)
        else:
            y=by_index[i]
            y['target']=r['tid']==by_id[r['did']]['tid']
            y['labels'],y['coverage']={},{}
            for a,v in y['arms'].items():
                def grade(s):
                    return labels['train',ds,r['db'],s,meta_row['gold']]
                y['labels'][a]=grade(v['chosen'])
                y['coverage'][a]=[(r['correct'][k] if s==r['sqls'][k] else grade(s)['ts'])
                                   for k,s in enumerate(v['slots'])]
        all_rows.append(y)
    changed_at_slot={}
    strata={}
    for a in ARMS[2:]:
        switches=Counter()
        by_gate={}
        for row in all_rows:
            if not row['target']:
                continue
            base=row['arms']['control']['slots']
            new=row['arms'][a]['slots']
            did,db,tid=row['did'],row['db'],row['tid']
            first=by_id[did]['groups']
            key=f"lead{len(first[0])}_runner{len(first[1])}"
            c=by_gate.setdefault(key,Counter())
            x,y=row['labels'][a]['ts'],row['labels']['control']['ts']
            c['turns']+=1
            c['wins']+=x>y
            c['losses']+=x<y
            runner_k=runner_slot(ds,did,tid)
            for k in RECEIVERS:
                if a.startswith('runner_') and k!=runner_k:
                    continue
                slot_kind='runner' if k==runner_k else 'leader'
                shown=first[1] if k==runner_k else first[0]
                present=signature(ds,db,base[shown[0]])
                before,after=(signature(ds,db,s[k]) for s in (base,new))
                old,right=(row['coverage'][x][k] for x in ('control',a))
                switches[slot_kind+'_recipients']+=1
                switches[slot_kind+'_sql_changed']+=base[k]!=new[k]
                switches[slot_kind+'_execution_changed']+=before!=after
                switches[slot_kind+'_switch_to_shown']+=present is not None and before!=present and after==present
                switches[slot_kind+'_ts_gains']+=right>old
                switches[slot_kind+'_ts_losses']+=right<old
        changed_at_slot[a]=switches
        strata[a]=by_gate
    effects={}
    for a,b in [(a,'control') for a in ARMS if a not in ('archive','control')]+[
        ('conditions','results'),('control','archive'),('conditions','archive'),('results','archive'),
        ('runner_results','archive'),('runner_conditions','archive')]:
        x=count_pairs(all_rows,a,b)
        x['paired_exact_p']={}
        for metric in ('QM-ts','IM-ts'):
            w,l=x['metrics'][metric]
            n=w+l
            x['paired_exact_p'][metric]=min(1.0,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n) if n else 1.0
        x['wrong_plurality_converted']=0
        for r in all_rows:
            if not r['labels'][a]['ts'] or r['labels'][b]['ts']:
                continue
            g=groups(ds,r['db'],r['arms'][b]['slots'])
            right=max((len(v) for v in g if any(r['coverage'][b][k] for k in v)),default=0)
            wrong=max((len(v) for v in g if not any(r['coverage'][b][k] for k in v)),default=0)
            x['wrong_plurality_converted']+=bool(right and wrong>right)
        effects[a+'-'+b]=x
    summary=dict(dataset=ds,turns=len(table),dialogues=len({r['did'] for r in table}),
                 affected=len(cases),comparisons=effects,retained_archive_fallbacks=retained_archive_fallbacks,
                 slot_changes=changed_at_slot,gate_strata=strata,
                 arms={a:dict(metrics=raw_metrics(all_rows,[r['labels'][a] for r in all_rows]),
                              coverage=sum(any(r['coverage'][a]) for r in all_rows),
                              receiver_correct_at_target=[sum(y['coverage'][a][k] for y in all_rows if y['target'])
                                                          for k in RECEIVERS]) for a in ARMS},
                 requests={a:dict(logical=sum(c.values()),unique=len(c)) for a,c in requests.items()})
    assert all(v['logical']==2*len(cases) for v in summary['requests'].values())
    write(HERE/f'terminal_report_{ds}.json',summary)
    write(HERE/f'terminal_paired_{ds}.json',[r for r in all_rows if r['did'] in by_id])
    print('DONE',ds,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args(CLI_ARGS)
    systems=load_systems()
    cache=pickle.loads((EXPS/'e392_history_factorial'/'candidate_cache.pkl').read_bytes())
    pending=list(DATASETS)
    while pending:
        for ds in pending[:]:
            ids=[c['did'] for c in read(HERE/f'terminal_cases_{ds}.json')]
            waiting=[i for i in ids if not (HERE/'terminal_dialogs'/f'{ds}-{i}.json').is_file()]
            if waiting and args.wait:
                continue
            if waiting:
                raise ValueError(f'{ds}: {len(waiting)} incomplete dialogue files')
            score(ds,systems,cache)
            pending.remove(ds)
        if pending:
            time.sleep(20)
