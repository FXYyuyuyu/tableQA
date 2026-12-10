"""Diagnostic upper bound for duplicating one existing correct parent at slot eight."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

from run484 import HERE, ARMS, chains, mirror, read, snapshots, write
DS = sys.argv[1]
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
from score482 import ARCHIVE, frozen_system, score_job, select_rows


def audit(ds):
    paired = {(r['did'],r['tid']):r for r in read(HERE/f'paired_{ds}.json')}
    active = {did for did,_ in paired}
    traces = {d['did']:d for d in snapshots(ds) if d['did'] in active}
    table = list(mirror(ds))
    meta = read(HERE.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canon = read(HERE.parent/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    options = ['dup'+str(k) for k in range(7)]
    inputs, jobs = [], set()
    for i,(ref,r) in enumerate(zip(table,meta)):
        did,tid = r['did'],r['tid']
        if did not in traces:
            continue
        raw = [c['pred_sql'] for c in chains(traces[did]['turns'][tid])]
        seq = {a:raw for a in ('archive',*options)}
        if (did,tid) in paired:
            seq.update({a:raw+[raw[k]] for k,a in enumerate(options)})
        inputs.append((i,r,seq))
        jobs.update((ds,s,r['gold'],r['db']) for s in raw)
    cache = pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    empty = next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])
    for key in jobs-cache.keys():
        if not key[1]:
            cache[key] = empty
    output = select_rows(ds,inputs,jobs,('archive',*options),cache,{ds:{'S':frozen_system()}},canon)
    tasks = {}
    for r in output:
        x = paired.get((r['did'],r['tid']))
        if x:
            for a in options:
                s = r['arms'][a]['chosen']
                tasks['train',ds,r['db'],s,r['gold']] = None
    with ProcessPoolExecutor(6) as pool:
        tasks.update(pool.map(score_job, sorted(tasks), chunksize=3))
    counts, cases = Counter(), []
    for r in output:
        x = paired.get((r['did'],r['tid']))
        if not x:
            continue
        correct = x['coverage']['archive']
        outcomes = [tasks['train',ds,r['db'],r['arms'][a]['chosen'],r['gold']]['ts'] for a in options]
        if any(correct) and not x['labels']['archive']['ts']:
            counts['covered_missed'] += 1
            reachable = [k for k in range(7) if correct[k] and outcomes[k]]
            counts['rescued_by_any_correct_duplicate'] += bool(reachable)
            counts['any_duplicate_success'] += any(outcomes)
            cases.append(dict(did=r['did'],tid=r['tid'],db=r['db'],reachable=reachable))
        if x['labels']['archive']['ts']:
            counts['originally_correct'] += 1
            counts['vulnerable_to_any_wrong_duplicate'] += any(not correct[k] and not outcomes[k] for k in range(7))
    report = dict(counts=counts,cases=cases)
    write(HERE/f'headroom_{ds}.json',report)
    print(ds,counts,flush=True)


if __name__ == '__main__':
    audit(DS)
