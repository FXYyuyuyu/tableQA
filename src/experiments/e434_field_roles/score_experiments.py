"""Score alternate final submissions paired with the frozen seven-chain train predictions."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from field_roles import EXPS, HERE, di, load_module

trial = load_module('train_projection_scores',EXPS/'e433_projection_generation/score_trial.py')


def score_job(job):
    return trial.labels(job)


def prepare(ds, folder, prefix):
    frozen=di.read(EXPS/'e433_projection_generation'/f'paired_train_{ds}.json')
    outputs=di.read(folder/f'{prefix}_train_{ds}.json')
    canonical=di.read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    assert len(frozen)==len(outputs)==len(canonical)
    rows=[]
    jobs=set()
    for r,p,c in zip(frozen,outputs,canonical):
        assert all((rec['did'],rec['tid'],rec['db'])==(r['did'],r['tid'],r['db']) for rec in (p,c))
        base=r['pred']['base']
        assert c['sql']==base
        choices={'base':base,**{a:info['sql'] for a,info in p['arms'].items()}}
        rows.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],choices=choices,
                         labels={'base':r['labels']['base']},info=p))
        jobs.update(('train',ds,r['db'],sql,r['gold']) for sql in choices.values() if sql!=base)
    with ProcessPoolExecutor(6) as pool:
        cache=dict(pool.map(score_job,jobs))
    for r in rows:
        for a,s in r['choices'].items():
            key='train',ds,r['db'],s,r['gold']
            r['labels'][a]=r['labels']['base'] if s==r['choices']['base'] else cache[key]
    return rows


def comparison(rows,arm,base):
    grouped=defaultdict(list)
    events={}
    for r in rows:
        key=r['did'],r['tid']
        grouped[r['did']].append(dict(db=r['db'],labels=r['labels'][base],did=key[0],tid=key[1]))
        events[key]=dict(scores={arm:r['labels'][arm]})
    return di.scoring.summarize(grouped,events,arm)


def summarize(rows,arms):
    changed=[r for r in rows if len(set(r['choices'].values()))>1]
    result=dict(dialogues=len({r['did'] for r in rows}),turns=len(rows),databases=len({r['db'] for r in rows}),arms={})
    for arm in arms:
        counters=Counter()
        for r in rows:
            info=r['info']['arms'][arm]
            counters[info['reason']]+=1
        result['arms'][arm]=dict(reasons=counters,changed=sum(r['choices'][arm]!=r['choices']['base'] for r in rows),
                                 **comparison(rows,arm,'base'))
    result['direct']=dict(arm=arms[-1],control=arms[0],different_sql=sum(r['choices'][arms[0]]!=r['choices'][arms[-1]] for r in rows),
                          **comparison(rows,arms[-1],arms[0]))
    result['invalid_original_reference']=[(r['did'],r['tid'],r['db']) for r in rows if r['labels']['base']['invalid_reference']]
    result['changed_cases']=[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],choices=r['choices'],
                                  ts={a:l['ts'] for a,l in r['labels'].items()}) for r in changed]
    result['requests']=sorted({v['request'] for r in rows for v in r['info']['arms'].values() if v.get('request')})
    return result


def main():
    for folder,prefix,out,arms in [(HERE,'pred','report',('masked','history')),
                                   (EXPS/'e435_key_projection','pred','declared_report',('observed','reviewed')),
                                   (EXPS/'e435_key_projection','expanded','expanded_report',('observed','reviewed'))]:
        results={}
        for ds in ('sparc','cosql'):
            rows=prepare(ds,folder,prefix)
            summary=summarize(rows,arms)
            requests=summary.pop('requests')
            usage=Counter()
            for fingerprint in requests:
                packet=di.read(folder/'answers'/(fingerprint+'.json'))
                usage.update({k:packet['usage'][k] for k in ('prompt_tokens','completion_tokens')})
            summary['unique_requests']=len(requests)
            summary['tokens']=usage
            results[ds]=summary
            print(folder.name,prefix,ds,[(a,summary['arms'][a]['changed'],summary['arms'][a]['counts']) for a in arms],flush=True)
        di.write(folder/(out+'.json'),results)


if __name__=='__main__':
    main()
