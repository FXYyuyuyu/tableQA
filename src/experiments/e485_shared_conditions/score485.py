"""Score paired generations against identical six slots and audit discordant dialogs."""
import math
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'e479_constraint_sharing'
DS = sys.argv[1]
CLEAN = '--clean' in sys.argv
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
import score482 as score
from common482 import mirror, read, write

PAIRS = [('conditions1','control1'),('conditions2','control2'),('old_conditions','old_control'),
         ('control2','control1'),('conditions2','conditions1'),('control1','old_control'),('control2','old_control'),
         ('conditions1','old_control'),('conditions2','old_control'),('conditions1','archive'),('conditions2','archive'),
         ('conditions1','fixed_archive'),('conditions2','fixed_archive'),('control1','archive'),('control2','archive')]


def exact(w,l):
    return min(1.,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))


def run(ds,clean):
    tag='clean_' if clean else ''
    routes=read(OLD/f'six_{ds}.json')['cases']
    if clean:
        known=set(read(HERE.parent/'e476_evolutionary_chains'/'panels.json')[ds]['ids'])
        for ex,folder in [('e477_seven_call_evidence','cross_dialogs'),('e478_balanced_evidence','dialogs'),
                          ('e478_balanced_evidence','reference_dialogs')]:
            known.update(p.stem.split('-',1)[1] for p in (HERE.parent/ex/folder).glob(ds+'-*.json'))
        routes=[dict(r,observed_before=r['did'] in known) for r in read(HERE/f'clean_{ds}.json')]
    plan={r['did']:r for r in routes}
    events={}
    for r in routes:
        did,tid,k=r['did'],r['tid'],r['recipient']
        old=read(OLD/'terminal_dialogs'/f'{ds}-{did}.json')['arms']
        new=read(HERE/'events'/f'{ds}-{did}.json')
        assert (new['did'],new['tid'],new['recipient'])==(did,tid,k)
        base=old['control']['sqls']
        # Both native slots were regenerated in e479. Keep its other receiver fixed.
        original=original_traces[did]
        archived=original['turns'][tid]['arms']['independent']['chains'][k]['pred_sql']
        if clean:
            base=[c['pred_sql'] for c in original['turns'][tid]['arms']['independent']['chains']]
        offers={a:v['sql'] for a,v in new['outputs'].items()}
        offers.update(old_control=old['control']['sqls'][k],old_conditions=old['conditions']['sqls'][k],fixed_archive=archived)
        arms={}
        for a,sql in offers.items():
            pool=list(base)
            pool[k]=sql
            arms[a]=dict(sqls=pool,requests={str(s):'archived_or_paired' for s in (0,6)})
        events[did,tid]=dict(arms=arms)
    variants=('archive',*next(iter(events.values()))['arms'])
    score.VARIANTS['rep485']=variants
    table=list(mirror(ds))
    rows=score.label(ds,'rep485',score.frozen_system(),pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes()),
                     plan,events,table)
    for r in rows:
        r.pop('event',None)
    all_rows=rows+[dict(did=r['did'],tid=r['tid'],db=r['db'],labels=dict.fromkeys(variants,r['labels']),
                        coverage=dict.fromkeys(variants,r['correct']),arms=dict.fromkeys(variants,dict(chosen=r['selected'])))
                   for r in table if r['did'] not in plan]
    all_rows.sort(key=lambda r:(int(r['did']),r['tid']))
    assert len(all_rows)==len(table)
    effects={a+'-'+b:score.count_pairs(all_rows,a,b) for a,b in PAIRS}
    for x in effects.values():
        x['exact_im_p']=exact(*x['metrics']['IM-ts'])
    targets=[r for r in rows if (r['did'],r['tid']) in events]
    stable={r['did'] for r in targets if len({r['labels'][a]['ts'] for a in ('old_control','control1','control2')})==1}
    details={}
    for r in routes:
        did=r['did']
        seq=[x for x in rows if x['did']==did]
        terminal=seq[-1]
        assert terminal['tid']==r['tid']
        details[did]=dict(db=r['db'],tid=r['tid'],recipient=r['recipient'],known_before_e479=r['observed_before'],
                          qm={a:terminal['labels'][a]['ts'] for a in variants},
                          im={a:all(x['labels'][a]['ts'] for x in seq) for a in variants})
    cohorts={'stable_controls':stable,'unseen_before_e479':{r['did'] for r in routes if r['observed_before'] is False}}
    def subset(ids):
        return {a+'-'+b:{m:[sum(details[d][m][a]>details[d][m][b] for d in ids),
                              sum(details[d][m][a]<details[d][m][b] for d in ids)] for m in ('qm','im')}
                for a,b in PAIRS[:3]}
    old=read(OLD/f'six_{ds}.json')['comparisons']['all_runner_conditions']
    if not clean:
        assert effects['old_conditions-old_control']['metrics']['IM-ts']==old['dialogue']
        assert effects['old_conditions-old_control']['metrics']['QM-ts']==old['question']
    else:
        assert all(r['arms']['fixed_archive']==r['arms']['archive'] for r in rows)
    report=dict(dataset=ds,rows=len(table),dialogs=len({r['did'] for r in table}),triggered=len(routes),
                effects=effects,cases=details,subgroups={k:dict(n=len(v),effects=subset(v)) for k,v in cohorts.items()},
                receiver_correct={a:sum(r['coverage'][a][plan[r['did']]['recipient']] for r in targets) for a in variants},
                absolute={a:score.raw_metrics(all_rows,[r['labels'][a] for r in all_rows]) for a in variants})
    write(HERE/f'{tag}report_{ds}.json',report)
    print(ds,[(k,x['metrics']['QM-ts'],x['metrics']['IM-ts']) for k,x in effects.items()],flush=True)


if __name__=='__main__':
    from common482 import snapshots
    ids={x['did'] for x in read(OLD/f'six_{DS}.json')['cases']}
    if CLEAN:
        ids={x['did'] for x in read(HERE/f'clean_{DS}.json')}
    original_traces={d['did']:d for d in snapshots(DS) if d['did'] in ids}
    run(DS,CLEAN)
