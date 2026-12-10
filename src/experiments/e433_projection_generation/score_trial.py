"""Measure full-dialogue effects of generating a projection on the chosen row set."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import importlib.util
from pathlib import Path
import subprocess
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('output_generator',OUT/'run.py')
gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)
di=gen.di
from bounded_match import compare_pair

SETDIRS=[di.EXPS/'e278_train_testsuite/suite_train',di.EXPS/'e430_entity_relation/suite_extra',
         di.EXPS/'e427_previous_result/suite_extra',OUT/'suite_extra']


@lru_cache(None)
def fixtures(db):
    for directory in SETDIRS:
        paths=sorted((directory/db).glob('*.sqlite'))
        if len(paths)==40:return paths
    return []


def labels(job):
    split,ds,db,sql,gold=job
    if split=='dev':return job,di.scoring.label(split,ds,db,sql,gold)
    n=di.scoring.train_eval.normalize
    pred,r=n(sql),n(gold)
    def match(path):
        if not pred.strip():return False
        value=compare_pair(path,pred,r,'order by' in r.lower())
        return None if value is None else bool(value)
    original=match(di.ROOT/'data'/ds/'database'/db/(db+'.sqlite'))
    ex=bool(original)
    paths=fixtures(db)
    assert len(paths)==40,db
    _,em=di.scoring.em_worker((sql,gold,db))
    assert not em['error']
    return job,dict(ts=ex and all(match(p) is not False for p in paths),ex=ex,em=bool(em['value']),invalid_reference=original is None)


def assemble(split,ds):
    cases={(r['did'],r['tid']):r for r in di.read(OUT/f'panel_{split}_{ds}.json')}
    frozen=di.read(di.EXPS/'e422_observed_exclusion'/f'paired_{split}_{ds}.json')
    meta=list(di.rows(split,ds))
    result=[]
    for r,b in zip(meta,frozen):
        assert (r['did'],r['tid'],r['db'])==(b['did'],b['tid'],b['db'])
        sql=b['sql'];key=r['did'],r['tid']
        preds={'base':sql,'forward':sql,'agree':sql}
        record=dict(did=r['did'],tid=r['tid'],db=r['db'],gold=r['gold'],q=r['q'],pred=preds)
        if key in cases:
            c=cases[key]
            assert c['sql']==sql
            q=di.simple(sql)
            picks=[]
            for arm in ('forward','reverse'):
                p=di.read(OUT/'answers'/f"{split}-{ds}-{r['did']}-{r['tid']}-{arm}.json")
                picks.append(gen.canonical(p['parsed'],c['fields']))
            preds['forward']=gen.propose(sql,q,c['fields'],picks[0])
            if picks[0]==picks[1]:preds['agree']=preds['forward']
            record['picks']=picks
        result.append(record)
    assert len(result)==len(frozen)==len(meta)
    return result


def summarize(ds,records):
    groups=defaultdict(list)
    for r in records:groups[r['did']].append(r)
    out={}
    for arm in ('base','forward','agree'):
        dbs=[];matrices=[[],[]];wins=losses=changes=0
        for g in groups.values():
            dbs.append(g[0]['db'])
            for target,name in zip(matrices,('base',arm)):
                arr=np.array([[r['labels'][name][k] for k in ('em','ex','ts')] for r in g],int)
                target.append(np.r_[arr.sum(0),arr.all(0),len(g),1])
            for r in g:
                a,b=[r['labels'][name]['ts'] for name in ('base',arm)]
                wins+=b and not a;losses+=a and not b
                changes+=r['pred'][arm]!=r['pred']['base']
        base,value=map(np.array,matrices);dv=value-base
        units=sorted(set(dbs))
        bydb=np.array([dv[np.array(dbs)==db,:6].sum(0) for db in units])
        sizes=np.array([value[np.array(dbs)==db,6:].sum(0) for db in units])
        draw=np.random.default_rng(433).multinomial(len(units),[1/len(units)]*len(units),size=10000)
        ci=np.percentile(100*(draw@bydb)/np.repeat(draw@sizes,3,axis=1),[2.5,97.5],axis=0).T
        total=value.sum(0)
        out[arm]=dict(six=(100*total[:6]/np.repeat(total[6:],3)).tolist(),changed=changes,turns=[wins,losses],
                      dialogues=[int((dv[:,5]>0).sum()),int((dv[:,5]<0).sum())],ci=ci.tolist())
    return dict(invalid_reference_turns=[(r['did'],r['tid'],r['db']) for r in records if r['labels']['base'].get('invalid_reference')],dialogues=len(groups),turns=len(records),eligible=sum('picks' in r for r in records),arms=out)


def main(split):
    both={ds:assemble(split,ds) for ds in ('sparc','cosql')}
    if split=='train':
        missing=sorted({r['db'] for t in both.values() for r in t if not fixtures(r['db'])})
        if missing:
            subprocess.run([sys.executable,str(di.EXPS/'e278_train_testsuite/gen.py'),'train','40',str(SETDIRS[-1]),','.join(missing)],check=True)
            fixtures.cache_clear()
    results={}
    for ds,records in both.items():
        jobs={(split,ds,r['db'],sql,r['gold']) for r in records for sql in r['pred'].values()}
        with ProcessPoolExecutor(8) as pool:cache=dict(pool.map(labels,sorted(jobs),chunksize=4))
        for r in records:r['labels']={m:cache[split,ds,r['db'],s,r['gold']] for m,s in r['pred'].items()}
        results[ds]=summarize(ds,records)
        di.write(OUT/f'paired_{split}_{ds}.json',records)
        print(ds,results[ds]['arms']['agree'],flush=True)
    di.write(OUT/f'report_{split}.json',results)


if __name__=='__main__':
    main('train')
