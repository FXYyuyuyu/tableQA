"""Measure propagation using the SQL that was actually carried by the native slot."""
import json
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from common479 import DATASETS,EXPS,HERE,kind,mirror,snapshots,write
sys.path.insert(0,str(EXPS/'e471_repaired_consensus'))
from score_trial import score_job


def count(ds):
    table=list(mirror(ds))
    gold={(r['did'],r['tid']):r['gold'] for r in json.loads(
        (EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json').read_text())}
    index={(r['did'],r['tid']):r for r in table}
    raw={}
    cache={}
    for r in table:
        label=gold[r['did'],r['tid']]
        for sql,v in zip(r['sqls'],r['correct']):
            cache['train',ds,r['db'],sql,label]=v
    jobs=set()
    for d in snapshots(ds):
        for t in d['turns']:
            tid=t['tid']
            r=index[d['did'],tid]
            label=gold[d['did'],tid]
            chain=t['arms']['independent']['chains']
            assert all(c['question']==r['q'] for c in chain)
            slots=[('train',ds,r['db'],c['pred_sql'],label) for c in chain]
            raw[d['did'],tid]=slots
            jobs.update(slots)
    missing=sorted(jobs-cache.keys())
    print(ds,'unseen raw SQL evals',len(missing),flush=True)
    with ProcessPoolExecutor(6) as pool:
        for k,g in pool.map(score_job,missing,chunksize=3):
            cache[k]=g['ts']
    slots=defaultdict(lambda:[Counter() for _ in range(7)])
    counts=Counter()
    for r in table:
        if not r['tid']:
            previous=r
            previous_raw=[cache[k] for k in raw[r['did'],r['tid']]]
            continue
        assert r['did']==previous['did']
        current_raw=[cache[k] for k in raw[r['did'],r['tid']]]
        current=r['correct']
        covered_miss=any(current) and not r['labels']['ts']
        counts['followups']+=1
        counts['prev_correct_private_wrong']+=previous['labels']['ts'] and not all(previous_raw)
        counts['covered_miss_prev_correct_private_wrong']+=covered_miss and previous['labels']['ts'] and not all(previous_raw)
        counts['covered_miss_prev_correct_same_slot_twice_wrong']+=covered_miss and previous['labels']['ts'] and any(
            not prev and not now for prev,now in zip(previous_raw,current))
        for key in ('all',kind(r['q'])):
            for k,(a,b,c) in enumerate(zip(previous_raw,current_raw,current)):
                group='correct' if a else 'wrong'
                stats=slots[key][k]
                stats[group+'_previous']+=1
                stats[group+'_raw_current']+=b
                stats[group+'_repaired_current']+=c
        previous,previous_raw=r,current_raw
    write(HERE/f'e1_private_{ds}.json',dict(scope=counts,slots=slots,new_label_jobs=len(missing)))
    print('DONE',ds,flush=True)


if __name__=='__main__':
    for ds in DATASETS:
        count(ds)
