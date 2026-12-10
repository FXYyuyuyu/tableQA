"""Evaluate a closed-loop suffix intervention over the full pair of train mirrors."""
import json
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from e478_score import (DATASETS,EXPS,HERE,WAVE,read,write,source_dialogues,
                        count_pairs,raw_metrics,E,select_rows,score_job)
from e477_common import CORE,execute

ARMS=('control','current','balanced')
ALL=('archive',*ARMS)


def score(ds,systems,cache):
    run_ids=read(HERE/f'reference_run_ids_{ds}.json')
    regenerated={did:read(HERE/'reference_dialogs'/f'{ds}-{did}.json') for did in run_ids}
    source={d['did']:d for d in source_dialogues(ds) if d['did'] in regenerated}
    table=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    cal=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    inputs,jobs=[],set()
    for index,row in enumerate(table):
        did,j,db=(row[k] for k in ('did','tid','db'))
        if did not in regenerated:
            continue
        d=regenerated[did]
        old=[c['pred_sql'] for c in source[did]['turns'][j]['arms']['independent']['chains']]
        assert len(d['turns'])==len(source[did]['turns']) and d['db']==db
        new=d['turns'][j]
        for a in ARMS:
            assert all(new[a]['sqls'][k]==old[k] for k in CORE)
            assert set(map(int,new[a]['keys']))==(set(WAVE) if j>=d['start'] else set())
        arms={'archive':old,**{a:new[a]['sqls'] for a in ARMS}}
        inputs.append((index,row,arms))
        jobs.update((ds,s,row['gold'],db) for ss in arms.values() for s in ss)
    empty=next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])
    assert empty['value']['sql']=='' and empty['value']['executions']=={'':None}
    for k in jobs-cache.keys():
        if k[1]=='':
            cache[k]=empty
    rows=select_rows(ds,inputs,jobs,ALL,cache,systems,canonical)
    lookup={(r['did'],r['tid']):r for r in rows}
    grades={}
    future_jobs=set()
    for r,c,g in zip(table,cal,canonical):
        assert (r['did'],r['tid'])==(c['did'],c['tid'])==(g['did'],g['tid'])
        item=lookup.get((r['did'],r['tid']))
        if not item:
            continue
        def job(sql):
            return 'train',ds,r['db'],sql,r['gold']
        assert item['arms']['archive']['chosen']==g['sql'] and item['arms']['archive']['slots']==c['sqls']
        grades[job(g['sql'])]=c['base']
        for a in ALL:
            v=item['arms'][a]
            future_jobs.add(job(v['chosen']))
            future_jobs.update(job(s) for k,s in enumerate(v['slots']) if s!=c['sqls'][k])
    with ProcessPoolExecutor(6) as pool:
        grades.update(pool.map(score_job,sorted(future_jobs-grades.keys()),chunksize=2))
    output=[]
    for r,c,g in zip(table,cal,canonical):
        did,j=r['did'],r['tid']
        item=lookup.get((did,j))
        row=dict(did=did,tid=j,db=r['db'],q=r['q'],trigger=did in regenerated and j==regenerated[did]['start'],
                 arms={},labels={},coverage={},support={})
        for a in ALL:
            def label(s):
                return grades['train',ds,r['db'],s,r['gold']]
            v=item['arms'][a] if item else dict(chosen=g['sql'],slots=c['sqls'])
            row['arms'][a]=v
            row['labels'][a]=label(v['chosen']) if item else c['base']
            row['coverage'][a]=[c['flags'][k] if s==c['sqls'][k] else label(s)['ts'] for k,s in enumerate(v['slots'])]
            if item:
                sigs=[execute(ds,r['db'],s)[1] for s in v['slots']]
                counts=Counter(s for s in sigs if s is not None)
                correct={s for s,f in zip(sigs,row['coverage'][a]) if f and s is not None}
                row['support'][a]=dict(correct=max((n for s,n in counts.items() if s in correct),default=0),
                                       wrong=max((n for s,n in counts.items() if s not in correct),default=0))
        output.append(row)
    stats=dict(dataset=ds,dialogues=len({r['did'] for r in output}),turns=len(output),exposed=len(run_ids),
               decoded_per_arm=sum(2*(len(d['turns'])-d['start']) for d in regenerated.values()),arms={},comparisons={})
    for a in ALL:
        stats['arms'][a]=dict(final=raw_metrics(output,[r['labels'][a] for r in output]),
                             coverage=sum(any(r['coverage'][a]) for r in output))
    for a,b in [('balanced','control'),('balanced','current'),('current','control'),('balanced','archive'),('control','archive')]:
        diff=count_pairs(output,a,b)
        changed=[r for r in output if r['labels'][a]['ts']!=r['labels'][b]['ts']]
        diff['vote_changes']=[dict(did=r['did'],tid=r['tid'],db=r['db'],trigger=r['trigger'],
                                   win=r['labels'][a]['ts'],before=r['support'][b],after=r['support'][a])
                               for r in changed]
        stats['comparisons'][a+'-'+b]=diff
    write(HERE/f'reference_paired_{ds}.json',[r for r in output if r['did'] in regenerated])
    write(HERE/f'reference_report_{ds}.json',stats)
    print('DONE',ds,flush=True)


if __name__=='__main__':
    systems=E.load_frozen()
    pk=pickle.loads((EXPS/'e392_history_factorial'/'candidate_cache.pkl').read_bytes())
    for ds in DATASETS:
        score(ds,systems,pk)
