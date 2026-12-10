"""Score feedback and niche panels with the frozen repair, selection, and TS stack."""
import argparse
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from common482 import CORE, DATASETS, EXPS, HERE, RECEIVERS, chains, execute, mirror, read, snapshots, sqls, write

ARGS = sys.argv[1:]
from score480 import ARCHIVE, E, count_pairs, frozen_system, raw_metrics, score_job
from selection import select_rows

VARIANTS = {
    'empty': ('archive', 'control', 'feedback', 'control9', 'feedback9'),
    'niche': ('archive', 'control', 'reset', 'mutation'),
}
CONTRASTS = {
    'empty': (('feedback','control'),('feedback','archive'),('control','archive'),
              ('feedback9','control9'),('feedback9','archive'),('control9','archive')),
    'niche': (('reset','control'),('mutation','control'),('mutation','reset'),
              ('control','archive'),('reset','archive'),('mutation','archive')),
}


def load_panel(ds, method, partial):
    data = read(HERE/f'{method}_plan_{ds}.json')
    events, plan, missing = {}, {}, []
    for r in data if method=='empty' else data['dialogues']:
        did = r['did']
        f = HERE/f'{method}_dialogs'/f'{ds}-{did}.json'
        changed = method=='empty' or any(v['route'] for v in r['exposures'])
        if changed and not f.is_file():
            missing.append(did)
            if partial:
                continue
            continue
        plan[did] = r
        if not changed:
            continue
        raw = read(f)
        assert (raw['did'],raw['db']) == (did,r['db'])
        records = [raw] if method=='empty' else raw['turns']
        if method=='niche':
            start = min(x['tid'] for x in r['exposures'] if x['route'])
            assert [t['tid'] for t in records] == list(range(start,r['length']))
        else:
            assert raw['tid'] == r['tid']
        for event in records:
            events[did,event['tid']] = event
    if missing and not partial:
        raise FileNotFoundError(f'{method} {ds}: missing {len(missing)} dialogues {missing}')
    return plan,events,missing


def sequences(ds, method, archive, event):
    arms = VARIANTS[method]
    pools = dict.fromkeys(arms,archive)
    if event is None:
        return pools
    for name,r in event['arms'].items():
        pool = r['sqls']
        assert len(pool) == 7
        changed = tuple(map(int,r['requests']))
        assert all(sql == archive[k] for k,sql in enumerate(pool) if k not in changed)
        pools[name] = pool
        if method=='empty':
            assert changed == RECEIVERS and all(pool[k]==archive[k] for k in CORE)
            if event['full_empty']:
                pools[name+'9'] = archive+[pool[k] for k in RECEIVERS]
    assert all(a in pools for a in arms)
    return pools


def prepare(ds,method,plan,events,table,cache):
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    traces={d['did']:d for d in snapshots(ds) if d['did'] in plan}
    assert set(traces)==set(plan)
    inputs, jobs=[],set()
    assert len(meta)==len(table)
    for i,(r,ref) in enumerate(zip(meta,table)):
        did,tid,db=r['did'],r['tid'],r['db']
        assert (did,tid,db)==(ref['did'],ref['tid'],ref['db'])
        if did not in traces:
            continue
        raw=chains(traces[did]['turns'][tid])
        assert all(c['question']==r['q'] for c in raw)
        pools=sequences(ds,method,sqls(raw),events.get((did,tid)))
        inputs.append((i,r,pools))
        jobs.update((ds,s,r['gold'],db) for group in pools.values() for s in group)
    empty=next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])
    assert empty['value']['sql']=='' and empty['value']['executions']=={'':None}
    for k in jobs-cache.keys():
        if not k[1]:
            cache[k]=empty
    missing=sorted(jobs-cache.keys())
    print(method,ds,'prepared candidate jobs',len(missing),flush=True)
    return inputs,jobs


def label(ds, method, system, cache, plan, events, table):
    inputs,jobs=prepare(ds,method,plan,events,table,cache)
    canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    results=select_rows(ds,inputs,jobs,VARIANTS[method],cache,{ds:{'S':system}},canonical)
    tasks,labels=set(),{}
    for (i,_,_),r in zip(inputs,results):
        ref=table[i]
        archived=r['arms']['archive']
        assert (archived['chosen'],archived['slots'])==(ref['selected'],ref['sqls'])
        prefix='train',ds,r['db']
        key=lambda s: (*prefix,s,r['gold'])
        labels[key(ref['selected'])]=ref['labels']
        for v in r['arms'].values():
            tasks.add(key(v['chosen']))
            tasks.update(key(s) for k,s in enumerate(v['slots']) if k>=7 or s!=ref['sqls'][k])
    with ProcessPoolExecutor(6) as pool:
        labels.update(pool.map(score_job,sorted(tasks-labels.keys()),chunksize=2))
    for (i,_,_),r in zip(inputs,results):
        ref=table[i]
        key=lambda s: ('train',ds,r['db'],s,r['gold'])
        r['labels']={a:labels[key(v['chosen'])] for a,v in r['arms'].items()}
        r['coverage']={a:[ref['correct'][k] if k<7 and s==ref['sqls'][k] else labels[key(s)]['ts']
                          for k,s in enumerate(v['slots'])] for a,v in r['arms'].items()}
        r['event']=events.get((r['did'],r['tid']))
    return results


def flip(x,y):
    return [sum(a and not b for a,b in zip(x,y)),sum(b and not a for a,b in zip(x,y))]


def target_stats(ds, rows, a, b):
    outcome={}
    for key,rule in [('all',lambda r:True),('gold_nonempty',lambda r:execute(ds,r['db'],r['gold'])[0]=='ok'),
                     ('gold_empty',lambda r:execute(ds,r['db'],r['gold'])[0]=='empty')]:
        members=[r for r in rows if rule(r)]
        a_ts=[r['labels'][a]['ts'] for r in members]
        b_ts=[r['labels'][b]['ts'] for r in members]
        a_coverage=[any(r['coverage'][a]) for r in members]
        b_coverage=[any(r['coverage'][b]) for r in members]
        outcome[key]=dict(n=len(members),absolute=[sum(a_ts),sum(b_ts)],qm_ts=flip(a_ts,b_ts),
                          coverage=flip(a_coverage,b_coverage),
                          all_wrong=[sum(not x for x in a_coverage),sum(not x for x in b_coverage)])
    return outcome


def comparisons(rows,method):
    if not rows:
        return {}
    return {a+'-'+b:count_pairs(rows,a,b) for a,b in CONTRASTS[method]}


def request_summary(ds,events):
    by_arm={}
    for e in events.values():
        for a,v in e['arms'].items():
            by_arm.setdefault(a,Counter()).update(v['requests'].values())
    tokens={}
    for a,counts in by_arm.items():
        usage={k:read(HERE/'requests'/ds/(k+'.json'))['usage'] for k in counts}
        tokens[a]=dict(calls=sum(counts.values()),uncached=len(counts),
                       prompt_tokens=sum(usage[k]['prompt_tokens']*n for k,n in counts.items()),
                       completion_tokens=sum(usage[k]['completion_tokens']*n for k,n in counts.items()))
    return dict(arms=tokens,unique_across_arms=len(set().union(*by_arm.values())))


def receiver_results(ds, rows, a, b, slots):
    changes = Counter()
    for r in rows:
        for k in slots(r):
            after = execute(ds,r['db'],r['arms'][a]['slots'][k])[0]
            before = execute(ds,r['db'],r['arms'][b]['slots'][k])[0]
            changes[f'{before}_to_{after}'] += 1
    return changes


def summarize(ds,method,plan,events,rows,missing):
    reports=dict(dialogues=len(plan),turns=len(rows),missing=missing,requests=request_summary(ds,events),
                 absolute={a:raw_metrics(rows,[r['labels'][a] for r in rows]) for a in VARIANTS[method]},
                 complete_dialogues=comparisons(rows,method))
    if method=='empty':
        terminal=[r for r in rows if r['event']]
        true_full={d for d,x in plan.items() if x['full_empty']}
        reports['true_seven_empty_dialogues']=comparisons([r for r in rows if r['did'] in true_full],method)
        reports['terminal']={a+'-'+b:target_stats(ds,[r for r in terminal if '9' not in a+b or r['did'] in true_full],a,b)
                             for a,b in CONTRASTS[method]}
        reports['receiver_ts']=flip([r['coverage']['feedback'][k] for r in terminal for k in RECEIVERS],
                                    [r['coverage']['control'][k] for r in terminal for k in RECEIVERS])
        reports['receiver_execution']=receiver_results(ds,terminal,'feedback','control',lambda _:RECEIVERS)
    else:
        boundaries={(d,x['tid']):r['cohort'] for d,r in plan.items() for x in r['exposures']}
        cohorts={}
        for c in ('target','control'):
            items=[r for r in rows if plan[r['did']]['cohort']==c]
            active=[r for r in items if boundaries.get((r['did'],r['tid']))==c]
            cohorts[c]=dict(dialogues=len({r['did'] for r in items}),complete_dialogues=comparisons(items,method),
                            boundaries={a+'-'+b:target_stats(ds,active,a,b) for a,b in CONTRASTS[method]})
        reports['cohorts']=cohorts
        reports['interventions']=dict(reset=sum(len(e['route']['reset']) for e in events.values() if e['route']),
                                      mutation=sum(len(e['route']['mutation']) for e in events.values() if e['route']))
        reports['receiver_execution']=receiver_results(
            ds,[r for r in rows if r['event'] and r['event']['route']],'mutation','reset',
            lambda r:r['event']['route']['mutation'])
    return reports


def run(ds, method, system, cache, partial):
    plan,events,missing=load_panel(ds,method,partial)
    assert plan and events
    results=label(ds,method,system,cache,plan,events,list(mirror(ds)))
    report=summarize(ds,method,plan,events,results,missing)
    prefix='partial_' if partial else ''
    write(HERE/f'{prefix}{method}_paired_{ds}.json',results)
    write(HERE/f'{prefix}{method}_report_{ds}.json',report)
    print(method,ds,report['dialogues'],
          {a:x['metrics']['IM-ts'] for a,x in report['complete_dialogues'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=tuple(VARIANTS))
    p.add_argument('ds',choices=(*DATASETS,'all'))
    p.add_argument('--partial',action='store_true')
    args=p.parse_args(ARGS)
    system=frozen_system()
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    for ds in (DATASETS if args.ds=='all' else (args.ds,)):
        run(ds,args.method,system,cache,args.partial)
