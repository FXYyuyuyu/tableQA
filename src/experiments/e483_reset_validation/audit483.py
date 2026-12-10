"""Locate e482 panel flips and reconstruct their repaired execution clusters."""
import sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
PANEL=HERE.parent/'e482_niche_mutation'
sys.path.insert(0,str(PANEL))
from common482 import DATASETS, ROOT, execute, read, write
from score480 import E


def summary(ds,r,arm):
    pool=r['arms'][arm]['slots']
    db=r['db']
    database=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    by_signature=defaultdict(list)
    for k,s in enumerate(pool):
        observed=E.execute(s,database,typed=False) if s else None
        if observed is not None:
            by_signature[observed['sig']].append(k+1)
    selected=r['arms'][arm]['chosen']
    obs=E.execute(selected,database,typed=False) if selected else None
    return dict(groups=sorted(by_signature.values(),key=lambda g:(-len(g),g[0])),
                chosen_slots=by_signature.get(obs['sig'],[]) if obs else [],
                correct_slots=[k+1 for k,c in enumerate(r['coverage'][arm]) if c],
                ts=r['labels'][arm]['ts'],selected=selected,candidates=pool)


def audit(ds):
    plan={r['did']:r for r in read(PANEL/f'niche_plan_{ds}.json')['dialogues']}
    rows=read(PANEL/f'niche_paired_{ds}.json')
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['did']].append(r)
    out={}
    for a,b in [('reset','control'),('mutation','reset'),('control','archive')]:
        cases={}
        for did,turns in grouped.items():
            whole=[all(r['labels'][arm]['ts'] for r in turns) for arm in (a,b)]
            changed=[r for r in turns if r['labels'][a]['ts']!=r['labels'][b]['ts']
                     or any(r['coverage'][a])!=any(r['coverage'][b])]
            if not changed:
                assert whole[0]==whole[1]
                continue
            boundaries=[x['tid'] for x in plan[did]['exposures']]
            records=[]
            for r in changed:
                routes=[x for x in turns if x['tid']<=r['tid'] and x['event'] and x['event']['route']]
                previous=routes[-1] if routes else None
                route=previous['event']['route'] if previous else None
                records.append(dict(tid=r['tid'],q=r['q'],boundary=r['tid'] in boundaries,
                                    intervention=previous['tid'] if previous else None,route=route,
                                    changes=[k+1 for k,(x,y) in enumerate(zip(r['arms'][a]['slots'],r['arms'][b]['slots'])) if x!=y],
                                    gold_state=execute(ds,r['db'],r['gold'])[0],
                                    arms={arm:summary(ds,r,arm) for arm in (a,b)}))
            cases[did]=dict(db=turns[0]['db'],cohort=plan[did]['cohort'],im_ts=whole,turns=records)
        out[a+'-'+b]=cases
    write(HERE/f'e482_audit_{ds}.json',out)


if __name__=='__main__':
    for ds in DATASETS:
        audit(ds)
