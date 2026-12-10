from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(os.environ.get('ROWSET_EXPERIMENT_OUT',Path(__file__).resolve().parent)).resolve()
EXPS=HERE.parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import comparison,score_job,trial
read=trial.di.read
write=trial.di.write


def dialogs(split,ds):
    panel=read(HERE/f'panel_{split}_{ds}.json')
    ref=read(ROOT/'data'/ds/'train.json')
    ids=read(EXPS/('e147_train_mirror/mirror_ids.json' if ds=='sparc' else 'e326_cosql_train_mirror/dialog_ids_600.json'))
    if split=='mirror':
        ref=[g for g in ref if g['interaction']]
    rows=[]
    for d in panel:
        example=ref[ids[int(d['did'])] if split=='mirror' else d['did']]
        seq=read(HERE/'dialogs'/f"{split}-{ds}-{d['did']}.json")
        assert example['database_id']==d['db'] and len(seq)==len(example['interaction'])
        for j,(r,t) in enumerate(zip(seq,example['interaction'])):
            assert (r['did'],r['tid'],r['db'],r['q'])==(d['did'],j,d['db'],t['utterance'])
            for arm in ('local','closed','nearest'):
                if arm not in r['arms']:
                    continue
                previous=seq[j-1]['arms']['plain' if arm=='local' else 'closed']['sql'] if j else ''
                assert previous==r['arms'][arm]['prev']
            rows.append(dict(r,gold=t['query']))
    return rows


def label(ds,rows,pool=False):
    jobs=set()
    for r in rows:
        for a in r['arms'].values():
            for sql in [a['sql'],*a.get('candidates',[])]:
                jobs.add(('train',ds,r['db'],sql,r['gold']))
    with ProcessPoolExecutor(8) as workers:
        labels=dict(workers.map(score_job,sorted(jobs),chunksize=4))
    for r in rows:
        def lookup(sql):
            return labels['train',ds,r['db'],sql,r['gold']]
        r['labels']={name:lookup(a['sql']) for name,a in r['arms'].items()}
        if pool:
            r['flags']={name:[lookup(s)['ts'] for s in a['candidates']] for name,a in r['arms'].items()}


def changes(rows,new,base):
    turns=[]
    for r in rows:
        if r['labels'][new]['ts']!=r['labels'][base]['ts']:
            turns.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],win=r['labels'][new]['ts']))
    return turns


def summarize(rows,pool=False):
    pairs=[('plain','plain'),('local','plain'),('closed','plain'),('closed','local')]
    if 'nearest' in rows[0]['arms']:
        pairs.extend([('nearest','local'),('nearest','plain'),('closed','nearest')])
    if 'display' in rows[0]['arms']:
        pairs.append(('closed','display'))
    if pool:
        pairs.extend([('archive','archive'),('plain','archive'),('closed','archive')])
    report=dict(dialogues=len({r['did'] for r in rows}),turns=len(rows),dbs=len({r['db'] for r in rows}),
                invalid_reference=[(r['did'],r['tid'],r['db']) for r in rows if r['labels']['plain']['invalid_reference']],pairs={})
    for new,base in pairs:
        packet=comparison(rows,new,base)
        packet['different_sql']=sum(r['arms'][new]['sql']!=r['arms'][base]['sql'] for r in rows)
        packet['flips']=changes(rows,new,base)
        if pool:
            gained=[r for r in rows if any(r['flags'][new]) and not any(r['flags'][base])]
            lost=[r for r in rows if any(r['flags'][base]) and not any(r['flags'][new])]
            packet['pool']=dict(new=len(gained),lost=len(lost),new_and_submitted=sum(r['labels'][new]['ts'] for r in gained),
                                new_cases=[(r['did'],r['tid'],r['db']) for r in gained],
                                lost_cases=[(r['did'],r['tid'],r['db']) for r in lost])
        report['pairs'][new+'-'+base]=packet
    if pool:
        return report
    counts=defaultdict(Counter)
    for r in rows:
        for arm in r['arms']:
            a=r['arms'][arm]
            counts[arm][a.get('reason','ordinary')]+=1
            if a.get('reason') in ('rows','count','inherited','count_list','sort_list','repeat_list'):
                counts[arm]['compiled_from_'+a['origin']]+=1
        for arm in ('nearest','closed'):
            a=r['arms'].get(arm,{})
            t=a.get('anchor_turn')
            if t is not None and t<r['tid']-1:
                counts[arm]['cited_earlier_list']+=1
        previous_diff=r['arms']['closed']['prev']!=r['arms']['plain']['prev']
        if previous_diff:
            a=r['arms']['closed']
            section='followup_compiled' if a['reason'] in ('rows','count','inherited','count_list','sort_list','repeat_list') else 'followup_direct'
            c=counts[section]
            c['exposed']+=1
            c['sql_changed']+=a['sql']!=r['arms']['local']['sql']
            delta=int(r['labels']['closed']['ts'])-int(r['labels']['local']['ts'])
            c['wins']+=delta>0
            c['losses']+=delta<0
    report['actions']=counts
    costs={}
    last={r['did']:r['tid'] for r in rows}
    for arm in rows[0]['arms']:
        keys=set()
        logical=0
        for row in rows:
            r=row['arms'][arm]
            calls=r['direct']+([r['plan']] if r['plan'] else [])
            if arm=='local' and row['tid']<last[row['did']]:
                calls=list(dict.fromkeys(calls+row['arms']['plain']['direct']))
            keys.update(calls)
            logical+=len(calls)
        costs[arm]=dict(logical=logical,unique=len(keys))
    report['requests_per_policy']=costs
    return report


def main():
    trial.SETDIRS.extend([EXPS/'e436_display_history/suite_extra',EXPS/'e437_sort_contract/suite_extra',EXPS/'e438_rowset_generation/suite_extra',HERE/'suite_extra'])
    all_dbs={d['db'] for p in HERE.glob('panel_*.json') for d in read(p)}
    missing=sorted(x for x in all_dbs if not trial.fixtures(x))
    if missing:
        subprocess.run([sys.executable,str(EXPS/'e278_train_testsuite/gen.py'),'train','40',str(HERE/'suite_extra'),','.join(missing)],check=True)
        trial.fixtures.cache_clear()
    reports={}
    selection=os.environ.get('ROWSET_PART','')
    for ds in ('sparc','cosql'):
        reports[ds]={}
        splits=['mirror','fresh','motivation','pool']
        if (HERE/f'panel_legacy_{ds}.json').exists():
            splits.append('legacy')
        for split in splits:
            if selection and selection!=ds+'-'+split:
                continue
            if split=='motivation' and ds=='sparc':
                continue
            pool=split=='pool'
            checkpoint=HERE/f'metrics_{split}_{ds}.json'
            if checkpoint.exists() and (HERE/f'paired_{split}_{ds}.json').exists():
                reports[ds][split]=read(checkpoint)
                continue
            rows=read(HERE/f'pool_{ds}.json') if pool else dialogs(split,ds)
            label(ds,rows,pool)
            report=summarize(rows,pool)
            reports[ds][split]=report
            write(HERE/f'paired_{split}_{ds}.json',rows)
            write(checkpoint,report)
            print(ds,split,{k:d['counts'] for k,d in report['pairs'].items()},flush=True)
    if selection:
        return
    costs=defaultdict(Counter)
    for p in (HERE/'requests').glob('*.json'):
        a=read(p)
        costs[a['kind']].update(requests=1,prompt_tokens=a['usage']['prompt_tokens'],output_tokens=a['usage']['completion_tokens'])
    used=set()
    for ds,sections in reports.items():
        for split in sections:
            if split=='pool':
                continue
            for r in read(HERE/f'paired_{split}_{ds}.json'):
                for arm in r['arms'].values():
                    used.update(arm['direct'])
                    if arm['plan']:
                        used.add(arm['plan'])
    stored={p.stem for p in (HERE/'requests').glob('*.json')}
    write(HERE/'report.json',dict(datasets=reports,cost=costs,unique_requests_in_final_panels=len(used),
                                 new_requests_used=len(stored&used),cached_external_requests=len(used-stored),
                                 new_requests_outside_final_panels=len(stored-used)))


if __name__=='__main__':
    main()
