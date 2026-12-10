"""Common paired scoring for seven-chain replacements, database-held-out ranking and repairs."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json,pickle,sys
from pathlib import Path
from sqlglot import exp,parse_one,errors
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
stage=sys.argv[1]
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import comparison,prepare,score_job,trial
read=trial.di.read
write=trial.di.write
ARCH=EXPS/'e392_history_factorial'
trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))

def group(sql):
    try:t=parse_one(sql,read='sqlite')
    except (errors.SqlglotError,ValueError):return []
    return [k for k,ok in [('nested',t.find(exp.Subquery) is not None),('having',t.find(exp.Having) is not None),('group',t.find(exp.Group) is not None),('cte',t.find(exp.CTE) is not None)] if ok]

def slot(ds,base_cache):
    rows=read(HERE/f'pool_{ds}.json');arms=list(rows[0]['arms'])
    prepared=pickle.loads((HERE/f'prepared_{ds}.pkl').read_bytes())
    rr={r['did']:r for r in map(json.loads,(ARCH/f'dialogs_{ds}.jsonl').open())}
    dialogs={d['did']:read(HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json") for d in read(HERE/f'panel_mirror_{ds}.json')}
    canon={(r['did'],r['tid']):r for r in read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')}
    jobs=set()
    for r in rows:
        assert len(trial.fixtures(r['db']))==40
        for a in r['arms'].values():
            jobs.update(('train',ds,r['db'],sql,r['gold']) for sql in [a['sql'],*a['candidates']])
    with ProcessPoolExecutor(8) as workers:labels=dict(workers.map(score_job,sorted(jobs),chunksize=3))
    totals=defaultdict(Counter)
    for r in rows:
        did,j,db=r['did'],r['tid'],r['db'];source=rr[did]['turns'][j]['arms']['independent']['chains']
        r['labels']={};r['slot_labels']={};r['flags']={};r['types']=group(r['gold'])
        for a in arms:
            pred=r['arms'][a];raw=[c['pred_sql'] for c in source]
            if a!='archive':raw[1]=dialogs[did][j]['arms'][a]['sql']
            signals=[]
            for k,s in enumerate(raw):
                key=ds,s,r['gold'],db
                p=(prepared[key] if key in prepared else base_cache[key])['value']
                assert p['sql']==pred['candidates'][k]
                execution=p['executions'].get(p['sql'])
                signals.append(execution['sig'] if execution else None)
            flags=[labels['train',ds,db,s,r['gold']]['ts'] for s in pred['candidates']]
            r['flags'][a]=flags
            r['labels'][a]=labels['train',ds,db,pred['sql'],r['gold']]
            r['slot_labels'][a]=labels['train',ds,db,pred['candidates'][1],r['gold']]
            fs=totals[a]
            fs['correct_slot']+=flags[1];fs['covered']+=any(flags)
            fs['unique_slot']+=flags[1] and sum(flags)==1
            for k,x in enumerate(signals):
                if k==1:continue
                fs['pairs']+=1;fs['valid_pairs']+=signals[1] is not None and x is not None
                fs['agree']+=signals[1] is not None and signals[1]==x
            fs['gain']+=any(flags) and not any(r['flags']['archive'])
            fs['loss']+=not any(flags) and any(r['flags']['archive'])
            fs['selected_gain']+=not any(r['flags']['archive']) and r['labels'][a]['ts'] and any(flags)
        assert r['arms']['archive']['sql']==canon[did,j]['sql']
    effects={}
    for a in arms:
        paired=comparison(rows,a,'archive')
        chain=comparison([dict(r,labels=r['slot_labels']) for r in rows],a,'archive')
        effects[a]=dict(final=paired,chain=chain,candidates=totals[a])
    under={}
    for tag in ('nested','group','having','cte'):
        subset=[r for r in rows if tag in r['types']]
        under[tag]={a:dict(turns=len(subset),correct_slot=sum(r['flags'][a][1] for r in subset),covered=sum(any(r['flags'][a]) for r in subset),
                          final=sum(r['labels'][a]['ts'] for r in subset)) for a in arms}
    write(HERE/f'paired_{ds}.json',rows)
    return dict(turns=len(rows),dbs=len({r['db'] for r in rows}),dialogs=len(dialogs),arms=effects,subgroups=under)

def score_other(ds,folder,prefix,modes):
    rows=prepare(ds,folder,prefix)
    outcomes={m:comparison(rows,m,'base') for m in modes}
    write(folder/f'paired_{ds}.json',[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],labels=r['labels'],choices=r['choices']) for r in rows])
    for a,b in [('prior','uniform'),('trajectory','prior'),('combined','trajectory')]:
        if a in modes:outcomes[a+'-'+b]=comparison(rows,a,b)
    return outcomes

def main():
    if stage=='slot':
        cache=pickle.loads((ARCH/'candidate_cache.pkl').read_bytes())
        write(HERE/'report.json',{ds:slot(ds,cache) for ds in ('sparc','cosql')})
    elif stage=='rank':
        folder=EXPS/'e448_cluster_scores'
        write(folder/'report.json',{ds:score_other(ds,folder,'rank',('base','uniform','prior','trajectory','combined')) for ds in ('sparc','cosql')})
    else:
        folder=EXPS/'e449_mechanical_repair'
        all_scores={}
        for ds in ('sparc','cosql'):
            all_scores[ds]={}
            for a in ('typo','group','combined'):
                scores=score_other(ds,folder/a,'pool',('pool',))
                cases=read(folder/a/f'pool_train_{ds}.json');full=read(folder/a/f'paired_{ds}.json')
                details=[]
                for r,t in zip(cases,full):
                    if 'candidate_sql' not in r:continue
                    flags={name:[trial.labels(('train',ds,t['db'],s,t['gold']))[1]['ts'] for s in cs] for name,cs in r['candidate_sql'].items()}
                    details.append(dict(did=t['did'],tid=t['tid'],q=t['q'],db=t['db'],flags=flags))
                all_scores[ds][a]=dict(pair=scores['pool'],changes=details)
        write(folder/'report.json',all_scores)
if __name__=='__main__':main()
