from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e434_field_roles'))
from score_experiments import trial
read,write=trial.di.read,trial.di.write
def evaluate(job):
    ds,db,sql,gold=job
    n=trial.di.scoring.train_eval.normalize
    ref,pred=n(gold),n(sql)
    match=trial.compare_pair(trial.di.ROOT/'data'/ds/'database'/db/(db+'.sqlite'),pred,ref,'order by' in ref.lower()) if pred.strip() else False
    return job, bool(match)
def main():
    report={}
    for ds in ('sparc','cosql'):
        rows=read(H/f'pred_{ds}.json')+read(H/f'recombined_{ds}.json')
        jobs={(ds,r['db'],v['sql'],r['gold']) for r in rows for v in r['arms'].values()}
        with ProcessPoolExecutor(6) as p:lab=dict(p.map(evaluate,jobs,chunksize=2))
        sections=defaultdict(list)
        for r in rows:
            r['ex']={a:lab[ds,r['db'],v['sql'],r['gold']] for a,v in r['arms'].items()}
            sections[r['section']].append(r)
        report[ds]={}
        for sec in ('natural_pair','natural_single','recombined','controlled'):
            records=sections[sec];pairs=defaultdict(list)
            for r in records:
                if r['pair'] is not None:pairs[r['pair']].append(r)
            for v in pairs.values():assert len(v)==2 and {r['target'] for r in v}=={'KEEP','RESET'} and v[0]['qs'][0]==v[1]['qs'][0]
            correct=lambda r:r['arms']['scope']['scope']==r['target']
            tally={label:dict(total=sum(r['target']==label for r in records),correct=sum(correct(r) for r in records if r['target']==label)) for label in ('KEEP','RESET')}
            report[ds][sec]=dict(n=len(records),dbs=len({r['db'] for r in records}),scope=tally,pairs=len(pairs),
               both_scope=sum(all(map(correct,v)) for v in pairs.values()),both_ex={a:sum(all(r['ex'][a] for r in v) for v in pairs.values()) for a in ('direct','scope')},
               ex={a:sum(r['ex'][a] for r in records) for a in ('direct','scope')},ex_wins=sum(r['ex']['scope']>r['ex']['direct'] for r in records),ex_losses=sum(r['ex']['scope']<r['ex']['direct'] for r in records))
        write(H/f'scored_{ds}.json',rows)
    write(H/'report.json',report)
if __name__=='__main__':main()
