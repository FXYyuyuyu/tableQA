"""Freeze the first reset opportunity in every dialogue, without correctness filters."""
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
PANEL = EXPS/'e482_niche_mutation'
sys.path.insert(0,str(PANEL))
from common482 import DATASETS, chains, execute, mirror, niche, read, snapshots, sqls, write


def plan(ds):
    anchor = {(r['did'],r['tid']):r['selected'] for r in mirror(ds)}
    prior_panel = {r['did'] for r in read(PANEL/f'niche_plan_{ds}.json')['dialogues']}
    schedules = []
    counts = Counter()
    for d in snapshots(ds):
        did,db = d['did'],d['db']
        traces = d['turns']
        item = dict(did=did,db=db,length=len(traces),in_discovery=did in prior_panel)
        counts['dialogues'] += 1
        counts['turns'] += len(traces)
        if did in prior_panel:
            schedules.append(dict(item,route=None,discovery=True))
            continue
        for previous in traces[:-1]:
            tid = previous['tid']+1
            raw = sqls(chains(previous))
            route = niche(ds,db,raw,anchor[did,tid-1])
            if not route or not route['reset']:
                continue
            recipients = [{'slot':k,'status':execute(ds,db,raw[k])[0]} for k in route['reset']]
            item.update(tid=tid,route=dict(donor=route['donor'],winner=route['winner'],
                                            protected=route['protected'],receivers=recipients))
            count = len(recipients)
            counts['triggered'] += 1
            counts['slots'] += count
            counts['suffix_slot_turns'] += count*(len(traces)-tid)
            counts['multi_receiver'] += count>=2
            counts.update(r['status'] for r in recipients)
            break
        schedules.append(dict(dict.fromkeys(['route']),**item))
    assert len(schedules)==counts['dialogues']
    counts['discovery_excluded']=len(prior_panel)
    write(HERE/f'plan_{ds}.json',dict(counts=counts,dialogues=schedules))
    print(ds,dict(counts),flush=True)


if __name__=='__main__':
    for ds in DATASETS:
        plan(ds)
