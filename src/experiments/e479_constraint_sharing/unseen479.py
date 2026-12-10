"""Recompute matched flips after excluding dialogues used to design the intervention."""
import math
from collections import Counter,defaultdict

from common479 import DATASETS,EXPS,HERE,mirror,read,write


def check(ds):
    baseline=list(mirror(ds))
    tested=read(HERE/f'terminal_paired_{ds}.json')
    diff={(r['did'],r['tid']):r for r in tested}
    previous=set(read(EXPS/'e476_evolutionary_chains'/'panels.json')[ds]['ids'])
    for folder,name in [('e477_seven_call_evidence','cross_dialogs'),
                        ('e478_balanced_evidence','dialogs'),('e478_balanced_evidence','reference_dialogs')]:
        previous.update(p.stem.split('-',1)[1] for p in (EXPS/folder/name).glob(ds+'-*.json'))
    result={}
    for cohort in ('all','unseen_dialogues'):
        source=[r for r in baseline if cohort=='all' or r['did'] not in previous]
        out=dict(dialogues=len({r['did'] for r in source}),turns=len(source),effects={})
        out['terminal_triggers']=sum(diff.get((r['did'],r['tid']),{}).get('target',False) for r in source)
        for a in ('conditions','results','runner_conditions','runner_results'):
            rows=[]
            separate=defaultdict(list)
            for r in source:
                x=diff.get((r['did'],r['tid']))
                if x:
                    flags=x['labels'][a]['ts'],x['labels']['control']['ts']
                else:
                    flags=(r['labels']['ts'],)*2
                rows.append(flags)
                separate[r['did']].append(flags)
            dialogs=[(all(x for x,_ in g),all(y for _,y in g)) for g in separate.values()]
            out['effects'][a]={}
            for metric,series in [('QM-TS',rows),('IM-TS',dialogs)]:
                won=sum(x>y for x,y in series)
                lost=sum(x<y for x,y in series)
                n=won+lost
                p=min(1.,2*sum(math.comb(n,i) for i in range(min(won,lost)+1))/2**n) if n else 1.
                out['effects'][a][metric]=dict(won=won,lost=lost,delta=100*(won-lost)/len(series),exact_pair_p=p)
        result[cohort]=out
    calls={a:Counter() for a in ('control','conditions','results')}
    for p in (HERE/'terminal_dialogs').glob(ds+'-*.json'):
        item=read(p)
        for a in calls:
            for key in item['arms'][a]['keys'].values():
                request=read(HERE/'requests'/ds/(key+'.json'))
                calls[a]['requests']+=1
                for kind in ('prompt_tokens','completion_tokens'):
                    calls[a][kind]+=request['usage'][kind]
    result['terminal_new_model_usage']=calls
    assert result['all']['terminal_triggers']*2==calls['control']['requests']
    write(HERE/f'unseen_{ds}.json',result)


if __name__=='__main__':
    for ds in DATASETS:
        check(ds)
