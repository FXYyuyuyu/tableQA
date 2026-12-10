"""Exact terminal replay of a one-slot intervention after six ordinary candidates."""
import hashlib
import math
from collections import Counter, defaultdict

from common479 import DATASETS,EXPS,HERE,execute,groups,mirror,read,signature,write


def evaluate(ds):
    traced={(r['did'],r['tid']):r for r in read(HERE/f'terminal_paired_{ds}.json')}
    plan={r['did']:r for r in read(HERE/f'terminal_cases_{ds}.json')}
    old=set(read(EXPS/'e476_evolutionary_chains'/'panels.json')[ds]['ids'])
    for ex,folder in [('e477_seven_call_evidence','cross_dialogs'),('e478_balanced_evidence','dialogs'),
                      ('e478_balanced_evidence','reference_dialogs')]:
        old.update(x.stem.split('-',1)[1] for x in (EXPS/ex/folder).glob(ds+'-*.json'))
    pooled=[]
    events=[]
    counts=Counter()
    variants=('runner_conditions','runner_results')
    for r in mirror(ds):
        did,tid,db=(r[k] for k in ('did','tid','db'))
        prior=traced.get((did,tid))
        original=prior['labels']['control']['ts'] if prior else r['labels']['ts']
        current={a:original for a in variants}
        if prior and prior['target']:
            item=read(HERE/'terminal_dialogs'/f'{ds}-{did}.json')
            control=item['arms']['control']['sqls']
            flip=hashlib.sha256(f'e479/{ds}/{did}/{tid}'.encode()).digest()[0]%2
            recipient=(0,6)[1-flip]
            six=[k for k in range(7) if k!=recipient]
            ranked=groups(ds,db,control,six)
            b=plan[did]['groups'][1][0]
            target=signature(ds,db,control[b])
            if len(ranked)<2 or len(ranked[1])<2 or len(ranked[0])-len(ranked[1])>1:
                counts['insufficient_competition']+=1
            elif not all(execute(ds,db,control[g[0]])[0]=='ok' for g in ranked[:2]):
                counts['empty']+=1
            elif target not in [signature(ds,db,control[g[0]]) for g in
                               (ranked[:2] if len(ranked[0])==len(ranked[1]) else ranked[1:2])]:
                counts['second_cluster_changed']+=1
            else:
                counts['applied']+=1
                current={a:prior['labels'][a]['ts'] for a in variants}
                events.append(dict(did=did,tid=tid,db=db,prior=original,outcomes=current,
                                   votes=[len(g) for g in ranked],recipient=recipient,observed_before=did in old))
        pooled.append((did,original,r['labels']['ts'],current))
    result=dict(triggers=counts,cases=events,comparisons={})
    for name in ('all','unseen_dialogues'):
        active=[r for r in pooled if name=='all' or r[0] not in old]
        for variant in variants:
            for base,position in (('control',1),('archive',2)):
                seq=[(row[3][variant],row[position]) for row in active]
                by=defaultdict(list)
                for row,grades in zip(active,seq):
                    by[row[0]].append(grades)
                dia=[(all(x for x,_ in g),all(y for _,y in g)) for g in by.values()]
                def shifts(values):
                    return [sum(x>y for x,y in values),sum(x<y for x,y in values)]
                w,l=shifts(dia)
                n=w+l
                exact=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n) if n else 1.
                key=name+'_'+variant+('_archive' if base=='archive' else '')
                result['comparisons'][key]=dict(turns=len(active),dialogues=len(by),
                    question=shifts(seq),dialogue=[w,l],paired_exact_p_im_ts=exact)
    write(HERE/f'six_{ds}.json',result)


if __name__=='__main__':
    for ds in DATASETS:
        evaluate(ds)
