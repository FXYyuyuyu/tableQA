from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e434_field_roles'))
from score_experiments import trial
read,write=trial.di.read,trial.di.write
def evaluate(job):
    ds,db,sql,gold=job
    if not sql:return job,False
    norm=trial.di.scoring.train_eval.normalize
    return job,bool(trial.compare_pair(trial.di.ROOT/'data'/ds/'database'/db/(db+'.sqlite'),norm(sql),norm(gold),'order by' in gold.lower()))
if __name__=='__main__':
    out={}
    for ds in ('sparc','cosql'):
        data=read(H/f'probe_{ds}.json')
        jobs={(ds,d['db'],q,c['gold']) for d in data for c in d['cases'] for v in c['arms'].values() for q in [v['selected'],*[q for k,q in v['candidates']]]}
        with ProcessPoolExecutor(6) as ex:cache=dict(ex.map(evaluate,sorted(jobs),chunksize=3))
        group=defaultdict(Counter);design=defaultdict(Counter)
        for d in data:
            for arm in ('full','flat'):
                sub=[]
                for c in d['cases']:
                    hit=lambda s:cache[ds,d['db'],s,c['gold']]
                    v=c['arms'][arm];flags=[(k,hit(q)) for k,q in v['candidates']]
                    sub.append((any(h for k,h in flags),hit(v['selected'])))
                    if arm=='full':
                        for axis,wanted,index in [('pop',c['pop']=='all',lambda k:k//2),('view',c['view']=='replace',lambda k:k%2)]:
                            key=c[axis];z=design[key];z['n']+=1
                            z['assigned']+=any(h and index(k)==int(wanted) for k,h in flags)
                            z['opposite']+=any(h and index(k)!=int(wanted) for k,h in flags)
                z=group[arm];z['groups']+=1;z['all_covered']+=all(a for a,b in sub);z['all_selected']+=all(b for a,b in sub);z['covered']+=sum(a for a,b in sub);z['selected']+=sum(b for a,b in sub)
        out[ds]=dict(arms=group,role_check=design)
    write(H/'probe_report.json',out)
