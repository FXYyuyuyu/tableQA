from collections import Counter,defaultdict
import importlib.util
import json
from pathlib import Path

from projection import EXPS, propose

OUT=Path(__file__).resolve().parent
ROOT=EXPS.parents[1]
spec=importlib.util.spec_from_file_location('entity_metrics',EXPS/'e430_entity_relation/score.py')
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
read=metrics.read


def inputs(panel,ds,arm):
    if panel=='seven':
        qs={(r['did'],r['tid']):r for r in read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
        for r in read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json'):
            item=qs[r['did'],r['tid']]
            yield dict(did=r['did'],tid=r['tid'],db=r['db'],q=item['q'],sql=r['sql'],gold=item['gold'])
    else:
        folder=EXPS/panel
        train=read(ROOT/'data'/ds/'train.json')
        for d in read(folder/f'panel_{ds}.json'):
            for i,q in enumerate(d['qs']):
                name=arm if i else 'plain'
                packet=read(folder/'answers'/f"{ds}-{d['did']}-{i}-{name}.json")
                target=train[d['did']]['interaction'][i]
                assert q==target['utterance']
                yield dict(did=d['did'],tid=i,db=d['db'],q=q,sql=packet['sql'],gold=target['query'])


def audit(ds,data,tables):
    groups=defaultdict(list);counts=Counter();cases=[]
    for r in data:
        g=groups[r['did']]
        assert r['tid']==len(g)
        past=[x['q'] for x in g]+[r['q']]
        candidate,reason=propose(r['q'],r['sql'],g[-1]['after'] if g else '',past,ROOT/'data'/ds/'database'/r['db']/(r['db']+'.sqlite'),tables[r['db']])
        g.append(dict(r,after=candidate,reason=reason))
        counts[reason]+=1
    for g in groups.values():
        if all(r['sql']==r['after'] for r in g):continue
        correct=[[],[]]
        for r in g:
            lab=[]
            for i,k in enumerate(('sql','after')):
                _,v=metrics.score_sql((ds,r[k],r['gold'],r['db']))
                lab.append(v['ts'])
                correct[i].append(v['ts'])
            if r['sql']!=r['after']:cases.append(dict(r,ts=lab))
            counts['turn_wins']+=not lab[0] and lab[1]
            counts['turn_losses']+=lab[0] and not lab[1]
        old,new=map(all,correct)
        counts['dialog_wins']+=new and not old
        counts['dialog_losses']+=old and not new
    return dict(dialogues=len(groups),turns=sum(map(len,groups.values())),counts=counts,cases=cases)


def suite(db):
    for folder in (EXPS/'e278_train_testsuite/suite_train', EXPS/'e430_entity_relation/suite_extra', EXPS/'e427_previous_result/suite_extra'):
        paths=sorted((folder/db).glob('*.sqlite'))
        if len(paths)==40:return paths
    raise RuntimeError(f'Incomplete train suite: {db}')


if __name__=='__main__':
    metrics.suite=suite
    out={}
    for ds in ('sparc','cosql'):
        schemas={v['db_id']:{n.lower() for n in v['table_names_original']} for v in read(ROOT/'data'/ds/'tables.json')}
        out[ds]={}
        for p,a in [('seven','plain'),('e427_previous_result','plain'),('e428_result_metadata','plain'),('e427_previous_result','feedback')]:
            data=list(inputs(p,ds,a))
            result=audit(ds,data,schemas)
            out[ds][p+'_'+a]=result
            print(ds,p,a,result['counts'],flush=True)
    (OUT/'report.json').write_text(json.dumps(out,indent=2))
