from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]
from membership import matches,vocabulary,proposal
spec=importlib.util.spec_from_file_location('value_membership_selector',EXPS/'e437_sort_contract/select_pool.py')
sel=importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import prepare,comparison,trial,score_job
read=trial.di.read
write=trial.di.write

def main():
    sel.main(HERE)
    result={}
    trial.SETDIRS.extend(EXPS/f/'suite_extra' for f in ('e436_display_history','e437_sort_contract','e438_rowset_generation','e444_paired_referent','e445_projected_membership'))
    for ds in ('sparc','cosql'):
        mirrored=prepare(ds,HERE,'pool')
        result[ds]=dict(mirror=comparison(mirrored,'pool','base'),outside_motivation_db=comparison([r for r in mirrored if r['db']!='match_season'],'pool','base'))
        write(HERE/f'paired_mirror_{ds}.json',[{'did':r['did'],'tid':r['tid'],'db':r['db'],'labels':r['labels']} for r in mirrored])
        candidates=read(HERE/f'cases_{ds}.json')
        result[ds]['mirror_proposals']=len(candidates)
        result[ds]['p3_options']=sum(r['slot']==2 for r in candidates)
        result[ds]['p3_adoptions']=sum(r.get('accepted',False) for r in candidates)
        raw=read(ROOT/'data'/ds/'train.json')
        panel=read(HERE/f'panel_{ds}.json')
        missing=sorted({d['db'] for d in panel if not trial.fixtures(d['db'])})
        if missing:
            subprocess.run([sys.executable,str(EXPS/'e278_train_testsuite/gen.py'),'train','40',str(HERE/'suite_extra'),','.join(missing)],check=True)
            trial.fixtures.cache_clear()
        rows=[]
        for d in panel:
            a=read(HERE/'dialogs'/f"{ds}-{d['did']}.json")
            ref=raw[d['did']]
            assert d['db']==ref['database_id'] and d['qs']==[t['utterance'] for t in ref['interaction']]==[r['q'] for r in a]
            for j,(r,t) in enumerate(zip(a,ref['interaction'])):
                for b,p in r['arms'].items():
                    assert p['prior']==(a[j-1]['arms'][b]['sql'] if j else '')
                rows.append(dict(r,gold=t['query']))
        jobs={('train',ds,r['db'],p['sql'],r['gold']) for r in rows for p in r['arms'].values()}
        with ProcessPoolExecutor(8) as ex:
            cache=dict(ex.map(score_job,sorted(jobs),chunksize=3))
        for r in rows:
            r['labels']={b:cache['train',ds,r['db'],p['sql'],r['gold']] for b,p in r['arms'].items()}
        result[ds]['fresh']=dict(dialogues=len(panel),dbs=len({d['db'] for d in panel}),turns=len(rows),
                                 options=sum('option' in r['arms']['members'] for r in rows),
                                 adopted=sum(r['arms']['members'].get('option',{}).get('accepted',False) for r in rows),
                                 metrics=comparison(rows,'members','plain') if rows else None)
        write(HERE/f'paired_fresh_{ds}.json',rows)
    # Mechanism check on the previously observed e442 failure, isolated from the primary results.
    ds='cosql'
    d=next(d for d in read(EXPS/'e442_evidence_delta/paired_chain_cosql.json') if d['did']=='383' and d['tid']==3)
    db=d['db']
    voc=vocabulary(next(m for m in read(ROOT/'data'/ds/'tables.json') if m['db_id']==db))
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    arm=d['arms']['shared']
    alt=proposal(arm['prev'],arm['sql'],matches(d['q'],voc),voc,path)
    if alt:
        trace=read(EXPS/'e442_evidence_delta/dialogs/mirror-cosql-383.json')
        args=[arm['prev'],arm['sql'],alt,[r['q'] for r in trace[:4]],8018]
        # Keep generation imports separate from the legacy evaluator's module search path.
        script="import json,sys;sys.path.insert(0,sys.argv[1]);from run_membership import decide;print(json.dumps(decide(*json.load(sys.stdin))))"
        reply=subprocess.run([sys.executable,'-c',script,str(HERE)],input=json.dumps(args),text=True,capture_output=True,check=True)
        judge=json.loads(reply.stdout.strip().splitlines()[-1])
        labels={k:trial.labels(('train',ds,db,v,d['gold']))[1] for k,v in [('raw',arm['sql']),('option',alt['proposal'])]}
        result['motivating_e442_case']=dict(alt,judge=judge,labels=labels,raw=arm['sql'],gold=d['gold'])
    write(HERE/'report.json',result)
    print(result,flush=True)

if __name__=='__main__':
    main()
