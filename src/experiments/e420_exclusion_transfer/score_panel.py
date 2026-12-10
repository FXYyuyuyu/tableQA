from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import sys

from run_panel import OUT, EXPS
sys.path.insert(0,str(EXPS/'e418_exclusion'))
from run import SETS, ROOT, read, write, variants
from score import label, summarize

spec=importlib.util.spec_from_file_location('filtered',EXPS/'e419_filtered_exclusion/run.py')
filter_module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(filter_module)


def assess(job):
    ds,did,j,db,q,gold=job
    sql=read(OUT/'answers'/f'{ds}-{did}-{j}.json')['sql']
    difference=variants(sql).get('difference')
    active=bool(difference) and filter_module.is_filtered(sql)
    after=difference if active else sql
    baseline=label('train',ds,db,sql,gold)
    assessed=label('train',ds,db,after,gold) if active else baseline
    return dict(did=did,tid=j,db=db,q=q,sql=sql,submitted=after,labels=baseline,after=assessed,changed=active)


def main():
    report={}
    for ds in SETS:
        data=read(ROOT/'data'/ds/'train.json')
        jobs=[]
        for d in read(OUT/f'panel_{ds}.json'):
            i=d['did']
            for j,(q,t) in enumerate(zip(d['questions'],data[i]['interaction'])):
                assert q==t['utterance']
                jobs.append((ds,i,j,d['db'],q,t['query']))
        with ProcessPoolExecutor(8) as pool:
            results=list(pool.map(assess,jobs))
        grouped=defaultdict(list)
        events={}
        for r in results:
            grouped[r['did']].append(r)
            if r['changed']:
                events[r['did'],r['tid']]={'scores':{'e419':r['after']}}
        write(OUT/f'paired_{ds}.json',results)
        report[ds]=dict(dialogues=len(grouped),turns=len(jobs),databases=len({r['db'] for r in results}),
                        changed=len(events),baseline=summarize(grouped,{},'base'),e419=summarize(grouped,events,'e419'))
        print(ds,len(events),report[ds]['e419']['counts'],flush=True)
    write(OUT/'report.json',report)


if __name__=='__main__':main()
