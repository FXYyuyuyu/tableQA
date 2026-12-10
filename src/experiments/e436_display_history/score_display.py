"""Evaluate final submissions and isolate downstream effects of a history intervention."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import di, trial, prepare, comparison, score_job


def report(rows,control):
    delta=comparison(rows,'history',control)
    changes=[]
    reasons=Counter()
    for r in rows:
        info=r['info']['arms']['history']
        reason=info['reason']
        reasons[reason]+=1
        before=r['choices'][control]
        after=r['choices']['history']
        if after!=before or reason=='carried' or ('raw' in info and info['raw']!=before):
            changes.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],reason=reason,
                                before=before,after=after,raw=info.get('raw'),ts=[r['labels'][control]['ts'],r['labels']['history']['ts']]))
    return dict(dialogues=len(set(r['did'] for r in rows)),turns=len(rows),databases=len(set(r['db'] for r in rows)),
                reasons=reasons,changes=changes,baseline=comparison(rows,control,control)['score'],
                invalid_orig_reference=[(r['did'],r['tid'],r['db']) for r in rows if r['labels'][control]['invalid_reference']],**delta)


def transfer(ds,folder=HERE):
    panel={d['did']:d for d in di.read(folder/f'panel_{ds}.json')}
    data=di.read(di.ROOT/'data'/ds/'train.json')
    rows=[]
    jobs=set()
    used=set()
    for r in di.read(folder/f'transfer_{ds}.json'):
        did,tid,db=r['did'],r['tid'],r['db']
        turn=data[did]['interaction'][tid]
        assert turn['utterance']==r['q']==panel[did]['qs'][tid] and db==data[did]['database_id']
        pred={k:a['sql'] for k,a in r['arms'].items()}
        rows.append(dict(did=did,tid=tid,db=db,q=r['q'],gold=turn['query'],choices=pred,info=r))
        jobs.update(('train',ds,db,s,turn['query']) for s in pred.values())
        used.update(arm['request'] for arm in r['arms'].values())
    assert len(rows)==sum(len(d['qs']) for d in panel.values())
    with ProcessPoolExecutor(8) as pool:
        labels=dict(pool.map(score_job,jobs,chunksize=3))
    for r in rows:
        r['labels']={a:labels['train',ds,r['db'],s,r['gold']] for a,s in r['choices'].items()}
    packet=report(rows,'plain')
    packet['unique_requests']=len(used)
    costs=Counter()
    for name in used:
        usage=di.read(folder/'answers'/(name+'.json'))['usage']
        costs.update({k:usage[k] for k in ('prompt_tokens','completion_tokens')})
    packet['tokens']=costs
    packet['changed_input_turns']=sum(r['info']['arms']['history']['request']!=r['info']['arms']['plain']['request'] for r in rows)
    di.write(folder/f'scored_transfer_{ds}.json',rows)
    return packet


def main():
    trial.SETDIRS.append(HERE/'suite_extra')
    missing={p['db'] for ds in ('sparc','cosql') for p in di.read(HERE/f'panel_{ds}.json') if not trial.fixtures(p['db'])}
    if missing:
        subprocess.run([sys.executable,str(EXPS/'e278_train_testsuite/gen.py'),'train','40',str(HERE/'suite_extra'),','.join(sorted(missing))],check=True)
        trial.fixtures.cache_clear()
    results={}
    for ds in ('sparc','cosql'):
        a=report(prepare(ds,HERE,'mirror'),'base')
        b=transfer(ds)
        results[ds]=dict(mirror=a,transfer=b)
        print(ds,[(m,p['counts'],p['reasons']) for m,p in results[ds].items()],flush=True)
    di.write(HERE/'report.json',results)


if __name__=='__main__':
    main()
