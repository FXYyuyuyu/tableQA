"""Rebuild the frozen selector on complete gold-blind reset validation dialogues."""
import argparse
import math
import pickle
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
from common482 import DATASETS, mirror, read, write

ARGS=sys.argv[1:]
from score480 import ARCHIVE, count_pairs, frozen_system, raw_metrics
from score482 import VARIANTS, label

METHOD='reset483'
ARMS=('archive','control','reset','failed_only')
VARIANTS[METHOD]=ARMS
CONTRASTS=(('reset','control'),('failed_only','control'),('failed_only','reset'),
           ('control','archive'),('reset','archive'),('failed_only','archive'))


def load(ds,partial):
    plan=read(HERE/f'plan_{ds}.json')
    selected,events,missing={},{},[]
    for r in plan['dialogues']:
        if r['in_discovery']:
            continue
        did=r['did']
        if not r['route']:
            selected[did]=r
            continue
        path=HERE/'dialogs'/f'{ds}-{did}.json'
        if not path.exists():
            missing.append(did)
            continue
        d=read(path)
        assert (d['did'],d['db'],d['start'])==(did,r['db'],r['tid'])
        assert [t['tid'] for t in d['turns']]==list(range(r['tid'],r['length']))
        selected[did]=r
        receivers={x['slot']:x['status'] for x in r['route']['receivers']}
        failed={k for k,v in receivers.items() if v in ('error','empty')}
        for t in d['turns']:
            ctrl=t['arms']['control']
            full=t['arms']['reset']
            assert set(map(int,ctrl['requests']))==set(map(int,full['requests']))==set(receivers)
            pool=[full['sqls'][k] if k in failed else s for k,s in enumerate(ctrl['sqls'])]
            req={k:full['requests'][k] if int(k) in failed else value for k,value in ctrl['requests'].items()}
            t['arms']['failed_only']=dict(sqls=pool,requests=req)
            events[did,t['tid']]=t
    if missing and not partial:
        raise FileNotFoundError((ds,len(missing),missing))
    expected=plan['counts']['dialogues']-plan['counts']['discovery_excluded']
    assert len(selected)+len(missing)==expected
    return selected,events,missing


def exact(wins,losses):
    size=wins+losses
    return min(1.,2*sum(math.comb(size,i) for i in range(min(wins,losses)+1))/2**size)


def pairs(rows):
    if not rows:
        return {}
    comparison={}
    for a,b in CONTRASTS:
        p=count_pairs(rows,a,b)
        p['im_ts_exact_p']=exact(*p['metrics']['IM-ts'])
        comparison[f'{a}-{b}']=p
    return comparison


def request_cost(ds,events):
    calls={a:Counter() for a in ARMS[1:]}
    for e in events.values():
        for a,v in e['arms'].items():
            calls[a].update(v['requests'].values())
    unique=set().union(*calls.values())
    use={k:read(HERE/'requests'/ds/(k+'.json'))['usage'] for k in unique}
    return dict(unique_requests=len(unique),arms={
        a:dict(logical_calls=sum(xs.values()),unique_requests=len(xs),
               **{key:sum(use[k][key]*n for k,n in xs.items()) for key in ('prompt_tokens','completion_tokens')})
        for a,xs in calls.items()})


def shifts(values):
    return [sum(a and not b for a,b in values),sum(b and not a for a,b in values)]


def per_round(rows,plan):
    cohorts={'all_suffix':[],'boundary':[],'later':[],'anchor_ts_correct':[],'anchor_ts_wrong':[]}
    prior={(r['did'],r['tid']):r for r in rows}
    local={}
    for r in rows:
        if not r['event']:
            continue
        cohorts['all_suffix'].append(r)
        first=r['tid']==plan[r['did']]['tid']
        cohorts['boundary' if first else 'later'].append(r)
        if first:
            old=prior[r['did'],r['tid']-1]['labels']['archive']['ts']
            local[r['did']]=old
        cohorts['anchor_ts_correct' if local[r['did']] else 'anchor_ts_wrong'].append(r)
    details={}
    for cohort,items in cohorts.items():
        summary={}
        for a,b in CONTRASTS:
            q=[(r['labels'][a]['ts'],r['labels'][b]['ts']) for r in items]
            co=[(any(r['coverage'][a]),any(r['coverage'][b])) for r in items]
            receivers=[(r['coverage'][a][k],r['coverage'][b][k]) for r in items
                       for k in map(int,r['event']['arms']['control']['requests'])]
            summary[f'{a}-{b}']=dict(qm_ts=shifts(q),coverage=shifts(co),receivers_ts=shifts(receivers))
        details[cohort]=dict(turns=len(items),contrasts=summary)
    return details


def diversity(rows,plan,system):
    first=[r for r in rows if r['event'] and r['tid']==plan[r['did']]['tid']]
    result={}
    for a in ARMS:
        counts=Counter()
        entropy=0.
        for r in first:
            flags=r['coverage'][a]
            sig=[(system.exq(s,r['db']) or {}).get('sig') if s else None for s in r['arms'][a]['slots']]
            clusters=Counter(x for x in sig if x is not None)
            total=sum(clusters.values())
            entropy-=sum((n/total)*math.log2(n/total) for n in clusters.values())
            counts['all_wrong']+=not any(flags)
            for i,j in combinations(range(7),2):
                if not (flags[i] and flags[j]):
                    counts['pairs_with_error']+=1
                    counts['pairs_same_wrong']+=not flags[i] and not flags[j] and sig[i] is not None and sig[i]==sig[j]
        result[a]=dict(counts,mean_entropy=entropy/len(first) if first else None)
    return result


def run(ds,partial=False):
    plan,events,missing=load(ds,partial)
    system=frozen_system()
    print(ds,'scoring distinct dialogues',len(plan),'generated',sum(bool(r['route']) for r in plan.values()),flush=True)
    output=label(ds,METHOD,system,pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes()),
                 plan,events,list(mirror(ds)))
    seen=Counter(r['did'] for r in output)
    assert all(seen[d]==r['length'] for d,r in plan.items())
    active=[r for r in output if plan[r['did']]['route']]
    silent=[r for r in output if not plan[r['did']]['route']]
    assert all(all(r['arms'][a]==r['arms']['archive'] for a in ARMS) for r in silent)
    # Before the first scheduled intervention every arm reads the same supply.
    assert all(all(r['arms'][a]==r['arms']['archive'] for a in ARMS) for r in active if r['event'] is None)
    eligibility={}
    for name,condition in [
        ('legal_singleton',lambda xs:any(x['status']=='ok' for x in xs)),
        ('failure_only',lambda xs:all(x['status']!='ok' for x in xs)),
        ('multiple_receivers',lambda xs:len(xs)>1),
    ]:
        group=[r for r in active if condition(plan[r['did']]['route']['receivers'])]
        eligibility[name]=dict(dialogues=len({r['did'] for r in group}),contrasts=pairs(group))
    report=dict(dialogues=len(plan),rows=len(output),triggered_dialogues=len({r['did'] for r in active}),
                missing=missing,
                absolute={a:raw_metrics(output,[r['labels'][a] for r in output]) for a in ARMS},
                held_out=pairs(output),exposed_dialogues=pairs(active),exposure_strata=eligibility,
                steps=per_round(output,plan),diversity=diversity(output,plan,system),
                requests=request_cost(ds,events))
    prefix='partial_' if partial else ''
    write(HERE/f'{prefix}report_{ds}.json',report)
    write(HERE/f'{prefix}paired_{ds}.json',output)
    print(ds,[(a,p['metrics']['QM-ts'],p['metrics']['IM-ts'],p['coverage'])
              for a,p in report['held_out'].items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DATASETS)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args(ARGS)
    run(args.ds,args.partial)
