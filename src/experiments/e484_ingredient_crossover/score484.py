"""Score additive offspring with the original repaired selector and full-dialogue TS."""
import json
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

from run484 import ARMS, HERE, chains, execute, mirror, read, snapshots, write
ORIGINAL_ARGS = sys.argv[1:]
DS = ORIGINAL_ARGS[0]
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
from score482 import ARCHIVE, count_pairs, frozen_system, raw_metrics, score_job, select_rows


def score(ds, components=False):
    variants = (*ARMS,'rewrite_only','links_only') if components else ARMS
    plan = {(r['did'],r['tid']):r for r in read(HERE/f'plan_{ds}.json')}
    active = {did for did,_ in plan}
    events = {}
    for key,r in plan.items():
        e = read(HERE/'events'/f"{ds}-{r['did']}.json")
        assert (e['did'],e['tid']) == key and set(e['arms']) == set(ARMS)
        assert e['plan_key'] == sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        if components:
            extra = read(HERE/'components'/f"{ds}-{r['did']}.json")
            assert (extra['did'],extra['tid'],extra['plan_key']) == (*key,e['plan_key'])
            assert set(extra['arms']) == {'rewrite_only','links_only'}
            e['arms'].update(extra['arms'])
        events[key] = e
    table = list(mirror(ds))
    meta = read(HERE.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canonical = read(HERE.parent/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    traces = {d['did']:d for d in snapshots(ds) if d['did'] in active}
    system = frozen_system()
    arms = ('archive',*variants)
    inputs, jobs, unchanged = [],set(),[]
    for i,(ref,r) in enumerate(zip(table,meta)):
        did,tid = r['did'],r['tid']
        assert (did,tid) == (ref['did'],ref['tid']) and ref['db'] == r['db']
        if did not in traces:
            unchanged.append(dict(did=did,tid=tid,db=r['db'],q=r['q'],
                                  arms=dict.fromkeys(arms,dict(chosen=ref['selected'],slots=ref['sqls'])),
                                  labels=dict.fromkeys(arms,ref['labels']),coverage=dict.fromkeys(arms,ref['correct'])))
            continue
        d = traces[did]
        raw = [c['pred_sql'] for c in chains(d['turns'][tid])]
        seq = dict.fromkeys(arms,raw)
        if (did,tid) in events:
            assert tid == len(d['turns'])-1
            seq.update({a:raw+[e['sql']] for a,e in events[did,tid]['arms'].items()})
        jobs.update((ds,s,r['gold'],r['db']) for pool in seq.values() for s in pool)
        inputs.append((i,r,seq))
    cache = pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    empty = next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])
    for key in jobs-cache.keys():
        if not key[1]:
            cache[key] = empty
    print(ds,'full repair/selection, uncached queries',len(jobs-cache.keys()),flush=True)
    rows = select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':system}},canonical)
    missing, grades = set(),{}
    for (i,_,_),r in zip(inputs,rows):
        ref = table[i]
        key = lambda s: ('train',ds,r['db'],s,r['gold'])
        grades[key(ref['selected'])] = ref['labels']
        assert ref['sqls'] == r['arms']['archive']['slots']
        for a in variants:
            output = r['arms'][a]
            assert output['slots'][:7] == ref['sqls']
            if (r['did'],r['tid']) in events:
                assert len(output['slots']) == 8
                missing.update([key(output['chosen']),key(output['slots'][7])])
            else:
                assert output == r['arms']['archive']
    with ProcessPoolExecutor(6) as pool:
        grades.update(pool.map(score_job,sorted(missing-grades.keys()),chunksize=2))
    stats = {a:Counter() for a in variants}
    for (i,_,_),r in zip(inputs,rows):
        ref = table[i]
        key = lambda s: ('train',ds,r['db'],s,r['gold'])
        r['labels'] = {a:grades[key(v['chosen'])] for a,v in r['arms'].items()}
        r['coverage'] = {a:list(ref['correct']) for a in arms}
        event = events.get((r['did'],r['tid']))
        if not event:
            continue
        for a in variants:
            sql = r['arms'][a]['slots'][7]
            child = grades[key(sql)]
            r['coverage'][a].append(child['ts'])
            ctr = stats[a]
            for metric in ('em','ts','ex'):
                ctr['child_'+metric] += child[metric]
            new = child['ts'] and not any(ref['correct'])
            ctr['new_coverage'] += new
            ctr['new_coverage_submitted_correct'] += new and r['labels'][a]['ts']
            ctr['base_wrong_covered_child_correct'] += child['ts'] and any(ref['correct']) and not ref['labels']['ts']
            sig = execute(ds,r['db'],sql)[1]
            for s,ok in zip(ref['sqls'],ref['correct']):
                ctr['both_wrong_pairs'] += not ok and not child['ts']
                ctr['same_result_both_wrong_pairs'] += not ok and not child['ts'] and sig is not None and sig == execute(ds,r['db'],s)[1]
            req = read(HERE/'waves_requests'/ds/(event['arms'][a]['request']+'.json'))
            for metric in ('prompt_tokens','completion_tokens'):
                ctr[metric] += req['usage'][metric]
    options = [('cross','plain'),('cross','archive'),('current','plain'),('cross','anchor'),('cross','current'),
               ('anchor','plain'),('plain','archive'),('current','archive')]
    if components:
        options.extend((a,b) for a in ('rewrite_only','links_only') for b in ('plain','archive'))
        options.extend(('current',b) for b in ('rewrite_only','links_only'))
    all_rows = sorted(rows+unchanged,key=lambda r:(int(r['did']),r['tid']))
    assert len(all_rows) == len(table) == len(meta)
    eligible = [r for r in rows if (r['did'],r['tid']) in events]
    baseline = Counter()
    for r in eligible:
        ok = r['labels']['archive']['ts']
        covered = any(r['coverage']['archive'])
        baseline['chosen_correct'] += ok
        baseline['covered_missed'] += covered and not ok
        baseline['all_wrong'] += not covered
    r = dict(rows=len(table),dialogues=len({r['did'] for r in table}),gated=len(plan),
             preview=sum(bool(r['anchor']) for r in plan.values()),baseline=baseline,
             eligible_values=sum(bool(r['ingredients']['links']['values']) for r in plan.values()),
             mean_calls=7+len(plan)/len(table),offspring=stats,
             absolute={a:raw_metrics(all_rows,[r['labels'][a] for r in all_rows]) for a in arms},
             contrasts={a+'-'+b:count_pairs(all_rows,a,b) for a,b in options})
    tag = 'components_' if components else ''
    write(HERE/f'{tag}paired_{ds}.json',eligible)
    write(HERE/f'{tag}report_{ds}.json',r)
    print(ds,[(k,v['metrics']['QM-ts'],v['metrics']['IM-ts']) for k,v in r['contrasts'].items()],flush=True)


if __name__ == '__main__':
    score(DS, '--components' in ORIGINAL_ARGS)
