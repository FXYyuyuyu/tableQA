from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import trial,score_job
read=trial.di.read
write=trial.di.write

def main():
    trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
    trial.SETDIRS.append(HERE/'suite_extra')
    report={}
    for ds in ('sparc','cosql'):
        panel=read(HERE/f'pairs_{ds}.json')
        missing=sorted({p['db'] for p in panel if not trial.fixtures(p['db'])})
        if missing:
            subprocess.run([sys.executable,str(EXPS/'e278_train_testsuite/gen.py'),'train','40',str(HERE/'suite_extra'),','.join(missing)],check=True)
            trial.fixtures.cache_clear()
        raw=read(ROOT/'data'/ds/'train.json')
        jobs=set()
        rows=[]
        for p in panel:
            db=p['db']
            ends=[]
            for i,j in p['ends']:
                g=raw[i]; t=g['interaction'][j]
                a=read(HERE/'dialogs'/f'{ds}-{i}-{j}.json')
                assert a['db']==g['database_id']==db and a['questions']==[t['utterance'] for t in g['interaction'][:j+1]]
                ends.append(dict(a,gold=t['query']))
            for k,a in enumerate(ends):
                jobs.update(('train',ds,db,b['sql'],a['gold']) for b in a['arms'].values())
                jobs.add(('train',ds,db,ends[1-k]['gold'],a['gold']))
            rows.append(dict(db=db,q=p['q'],ends=ends))
        with ProcessPoolExecutor(8) as ex:
            cache=dict(ex.map(score_job,sorted(jobs),chunksize=2))
        for p in rows:
            db=p['db']
            for k,e in enumerate(p['ends']):
                e['labels']={a:cache['train',ds,db,x['sql'],e['gold']] for a,x in e['arms'].items()}
                e['cross_reference']=cache['train',ds,db,p['ends'][1-k]['gold'],e['gold']]
            cross=[e['cross_reference'] for e in p['ends']]
            p['category']='unknown' if any(x['invalid_reference'] for x in cross) else 'different' if all(not x['ts'] for x in cross) else 'indistinguishable' if all(x['ts'] for x in cross) else 'asymmetric'
        result={}
        for c in ('all','different','indistinguishable','unknown','asymmetric'):
            group=[p for p in rows if c=='all' or p['category']==c]
            ends=[e for p in group for e in p['ends']]
            result[c]=dict(pairs=len(group),ds=len({p['db'] for p in group}),resolutions=sum(e['meaning'] is not None for e in ends),arms={})
            for a in ('blind','plain','own','matched','resolved'):
                result[c]['arms'][a]=dict(turns=sum(e['labels'][a]['ts'] for e in ends),both=sum(all(e['labels'][a]['ts'] for e in p['ends']) for p in group))
            for b in ('plain','matched'):
                paired=[(all(e['labels']['resolved']['ts'] for e in p['ends']),all(e['labels'][b]['ts'] for e in p['ends'])) for p in group]
                result[c]['vs_'+b]=dict(wins=sum(x and not y for x,y in paired),losses=sum(y and not x for x,y in paired))
        write(HERE/f'paired_{ds}.json',rows)
        report[ds]=result
        print(ds,{k:(v['pairs'],v['arms']['resolved']['both'],v['arms']['matched']['both']) for k,v in result.items()},flush=True)
    write(HERE/'report.json',report)

if __name__=='__main__':
    main()
