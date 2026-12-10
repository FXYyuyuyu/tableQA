from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e434_field_roles'))
from score_experiments import comparison,trial,score_job
trial.SETDIRS.extend(E/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
read,write=trial.di.read,trial.di.write
METRICS=('em','ex','ts')

def paired_counts(rows,a,b):
    groups=defaultdict(list)
    for row in rows:groups[row['did']].append(row)
    report={}
    for metric in METRICS:
        turns=[(r['labels'][a][metric],r['labels'][b][metric]) for r in rows]
        dialogs=[(all(r['labels'][a][metric] for r in g),all(r['labels'][b][metric] for r in g)) for g in groups.values()]
        for name,pairs in [('QM',turns),('IM',dialogs)]:
            report[name+'-'+metric]=[sum(x>y for x,y in pairs),sum(x<y for x,y in pairs)]
    return report

def main():
    report={}
    for ds in ('cosql','sparc'):
        rows=read(H/f'pool_{ds}.json')
        archive={(r['did'],r['tid']):r for r in read(E/'e448_cluster_scores'/f'calibration_{ds}.json')}
        traces={(r['did'],r['tid']):r for p in (H/'dialogs').glob(f'mirror-{ds}-*.json') for r in read(p)}
        jobs={('train',ds,r['db'],s,r['gold']) for r in rows for v in r['arms'].values() for s in [v['sql'],*v['candidates']]}
        with ProcessPoolExecutor(8) as pool:labels=dict(pool.map(score_job,sorted(jobs),chunksize=3))
        offers=Counter();uses=Counter()
        for r in rows:
            get=lambda s:labels['train',ds,r['db'],s,r['gold']]
            r['labels']={};r['cover']={};r['p3']={}
            for a,v in r['arms'].items():
                r['labels'][a]=get(v['sql']);r['p3'][a]=get(v['candidates'][2])['ts']
                r['cover'][a]=any(get(s)['ts'] for s in v['candidates'])
                if a=='archive':
                    ref=archive[r['did'],r['tid']]
                    assert r['labels'][a]==ref['base'] and [get(s)['ts'] for s in v['candidates']]==ref['flags']
                else:
                    trace=traces[r['did'],r['tid']]['arms'][a]
                    if trace['offered']:offers[a]+=1
                    if trace['used']:uses[a]+=1
                    for kind in set(trace['used']):uses[a+'_'+kind]+=1
        result=dict(dialogues=len(set(r['did'] for r in rows)),turns=len(rows),dbs=len(set(r['db'] for r in rows)),offered=offers,used=uses,comparisons={})
        for a,b in [('plain','archive'),('local','plain'),('closed','local'),('closed','archive')]:
            outcome=comparison(rows,a,b)
            result['comparisons'][a+'-'+b]=dict(counts=paired_counts(rows,a,b),ci=outcome['ci'],db_im_ts=outcome['db_im_net'],
                covered=[sum(r['cover'][a]>r['cover'][b] for r in rows),sum(r['cover'][a]<r['cover'][b] for r in rows)],
                p3=[sum(r['p3'][a]>r['p3'][b] for r in rows),sum(r['p3'][a]<r['p3'][b] for r in rows)],
                selected_new_coverage=sum(not r['cover'][b] and r['cover'][a] and r['labels'][a]['ts'] and not r['labels'][b]['ts'] for r in rows))
        write(H/f'paired_{ds}.json',rows)
        report[ds]=result
    write(H/'report.json',report)
if __name__=='__main__':main()
