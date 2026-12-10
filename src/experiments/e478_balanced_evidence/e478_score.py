"""Score real wave branches and quantify support for the selected current answer."""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ARMS=('control','balanced','niches','current')


def source_dialogues(ds):
    with (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as source:
        yield from map(json.loads,source)


def read_dialogues(ds):
    return (d for d in source_dialogues(ds) if len(d['turns'])==2)
sys.path.insert(0,str(EXPS/'e477_seven_call_evidence'))
from e477_common import CORE,WAVE,DATASETS,execute,read,write
from score_trial477 import count_pairs,raw_metrics
from reference_gate import contested_reference
sys.path.insert(0,str(EXPS/'e471_repaired_consensus'))
from selection import E,select_rows
from score_trial import score_job
from concurrent.futures import ProcessPoolExecutor


def score(ds,systems,cache):
    dialogs={d['did']:d for d in read_dialogues(ds)}
    results={d:read(HERE/'dialogs'/f'{ds}-{d}.json') for d in dialogs}
    cal=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    for record in results.values():
        assert set(record['arms'])==set(ARMS)
        old=record['archived']
        for arm in record['arms'].values():
            assert len(arm['sqls'])==7
            assert all(arm['sqls'][k]==old[k] for k in CORE)
            if record['groups']:
                assert set(map(int,arm['keys']))==set(WAVE)
            else:
                assert not arm['keys'] and arm['sqls']==old
    arms=('archive',*ARMS,'reference_only')
    keys={a:Counter() for a in ARMS}
    inputs,jobs=[],set()
    old_calls=Counter()
    references=set()
    for i,row in enumerate(meta):
        did,j,db=(row[k] for k in ('did','tid','db'))
        if did not in dialogs:
            continue
        rec=results[did]
        assert rec['db']==db
        previous,current=(t['arms']['independent']['chains'] for t in dialogs[did]['turns'])
        traces=previous if j==0 else current
        old=[c['pred_sql'] for c in traces]
        assert all(t['question']==row['q'] for t in traces)
        seq={'archive':old}
        old_calls['archive']+=sum(bool(t['requests'][0].get('direct_fallback')) for t in traces)
        old_calls['common']+=sum(bool(t['requests'][0].get('direct_fallback')) for k,t in enumerate(traces)
                                 if not (j and rec['groups'] and k in WAVE))
        for a in ARMS:
            seq[a]=rec['arms'][a]['sqls'] if j else old
            if j:
                keys[a].update(rec['arms'][a]['keys'].values())
        reference=rec['groups'] and j and contested_reference(ds,db,row['q'],rec['previous'])
        if reference:
            references.add(did)
        seq['reference_only']=seq['balanced' if reference else 'control']
        inputs.append((i,row,seq))
        jobs.update((ds,s,row['gold'],db) for seq in seq.values() for s in seq)
    rows=select_rows(ds,inputs,jobs,arms,cache,systems,canonical)
    known={}
    tasks=set()
    for i,row in zip((i for i,_,_ in inputs),rows):
        c=cal[i]
        assert row['arms']['archive']['slots']==c['sqls']
        db,ref=row['db'],row['gold']
        known['train',ds,db,row['arms']['archive']['chosen'],ref]=c['base']
        for a in arms:
            p=row['arms'][a]
            tasks.update(('train',ds,db,s,ref) for s in [p['chosen'],*p['slots']])
    with ProcessPoolExecutor(6) as workers:
        known.update(workers.map(score_job,sorted(tasks-known.keys()),chunksize=2))
    for i,row in zip((i for i,_,_ in inputs),rows):
        row['labels'],row['coverage'],row['slot_labels'],row['support']={},{},{},{}
        row['trigger']=(row['tid']==1 and bool(results[row['did']]['groups']))
        row['reference_trigger']=row['tid']==1 and row['did'] in references
        for a in arms:
            p=row['arms'][a]
            label=lambda s:known['train',ds,row['db'],s,row['gold']]
            row['labels'][a]=label(p['chosen'])
            row['slot_labels'][a]=[label(s) for s in p['slots']]
            row['coverage'][a]=[g['ts'] for g in row['slot_labels'][a]]
            sigs=[execute(ds,row['db'],s)[1] for s in p['slots']]
            selected=execute(ds,row['db'],p['chosen'])[1]
            groups=Counter(x for x in sigs if x is not None)
            positive={x for x,good in zip(sigs,row['coverage'][a]) if x is not None and good}
            row['support'][a]=dict(chosen=groups.get(selected,0),max=max(groups.values(),default=0),
                                   correct_peak=max((groups[x] for x in positive),default=0),
                                   correct=sum(row['coverage'][a]),
                                   wrong_peak=max((n for sig,n in groups.items()
                                       if sig not in positive),default=0))
        assert row['coverage']['archive']==cal[i]['flags']
    same_panel=set(read(EXPS/'e476_evolutionary_chains'/'panels.json')[ds]['ids'])
    external=[r for r in rows if r['did'] not in same_panel]
    previous_by_id={r['did']:r for r in rows if not r['tid']}
    out=dict(dataset=ds,split='train',turns=len(rows),dialogues=len(dialogs),triggers=sum(r['trigger'] for r in rows),
             reference_triggers=len(references),
             arms={a:dict(final=raw_metrics(rows,[r['labels'][a] for r in rows]),
                        covered=sum(any(r['coverage'][a]) for r in rows),
                        slots=[raw_metrics(rows,[r['slot_labels'][a][k] for r in rows]) for k in range(7)]) for a in arms},
             contrasts={},historical_retry_calls=old_calls,calls={},outside_e476={},error_after_error={})
    for a in arms:
        events=[(previous_by_id[r['did']]['coverage'][a][k],r['coverage'][a][k])
                for r in rows if r['trigger'] for k in WAVE]
        out['error_after_error'][a]=[sum(not p and not q for p,q in events),sum(not p for p,q in events)]
    for a in ARMS:
        tokens=Counter()
        for key,count in keys[a].items():
            packet=read(HERE/'requests'/ds/(key+'.json'))
            tokens.update({kind:count*packet['usage'][kind] for kind in ('prompt_tokens','completion_tokens')})
        out['calls'][a]=dict(theoretical_slots=7*len(rows),new_calls=sum(keys[a].values()),
                             unique=len(keys[a]),new_tokens=tokens)
    for a,b in [('control','archive'),('balanced','control'),('niches','control'),('balanced','archive'),('niches','archive'),('current','control'),('balanced','current'),('reference_only','control')]:
        out['contrasts'][a+'-'+b]=count_pairs(rows,a,b)
        out['outside_e476'][a+'-'+b]=dict(dialogues=len({r['did'] for r in external}),
                                          **count_pairs(external,a,b))
        rr=[r for r in rows if r['labels'][a]['ts']>r['labels'][b]['ts']]
        out['contrasts'][a+'-'+b]['gains_with_existing_coverage']=sum(any(r['coverage'][b]) for r in rr)
        out['contrasts'][a+'-'+b]['gains_after_wrong_plurality']=sum(
             any(r['coverage'][b]) and r['support'][b]['wrong_peak']>r['support'][b]['correct_peak'] for r in rr)
    write(HERE/f'paired_{ds}.json',rows)
    write(HERE/f'report_{ds}.json',out)
    print('DONE',ds,flush=True)


if __name__=='__main__':
    cache=pickle.loads((EXPS/'e392_history_factorial'/'candidate_cache.pkl').read_bytes())
    systems=E.load_frozen()
    for ds in DATASETS:
        score(ds,systems,cache)
