from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import importlib.util
import sys
import numpy as np
from run import OUT, EXPS, ROOT, read, write, rows, witness, tree, exp

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

sys.path[:0]=[str(EXPS/'e350_normalized_history'),str(EXPS/'e149_oracle_anatomy'),str(EXPS/'e364_semantic_beam')]
train_eval=load_module('train_labels',EXPS/'e350_normalized_history/evaluate.py')
sys.argv=[__file__,'frozen_ref']
dev_eval=load_module('dev_labels',EXPS/'e396_dev_history/evaluate.py')
from result_identity import install
from supplement_em import em_worker
install()

@lru_cache(None)
def label(split,ds,db,sql,gold):
    if split=='train':
        lab=train_eval.target_label(ds,sql,gold,db)['normal']
    else:
        dirs=dict(ts=ROOT/'data/sparc/database-testsuite',ex=ROOT/'data'/ds/'database')
        lab={k:bool(dev_eval.bounded_execution_match(str(p/db/(db+'.sqlite')),sql,gold,False,False,False))
             for k,p in dirs.items()}
    _,packet=em_worker((sql,gold,db))
    assert not packet['error'],packet
    return dict(lab,em=packet['value'])


def annotate(job):
    split,ds,e=job
    independent=read(OUT/'answers'/(e['name']+'.json'))['sql']
    arms=dict(e['variants'],independent=independent or e['sql'])
    chosen=False
    if isinstance(tree(independent),exp.Except):
        sig=witness(ds,e['db'],independent)
        chosen=sig is not None and sig==witness(ds,e['db'],arms['difference'])
    arms['confirmed']=arms['difference'] if chosen else e['sql']
    e['confirmed']=chosen
    if 'variants' in e: del e['variants']
    e['predictions']=arms
    e['scores']={m:label(split,ds,e['db'],s,e['gold']) for m,s in arms.items()}
    assert label(split,ds,e['db'],e['sql'],e['gold'])==e['labels'],(ds,e['name'],e['labels'])
    return e


def summarize(grouped,events,m):
    totals=Counter()
    per_db=defaultdict(lambda:np.zeros(8,int))
    total=np.zeros(8,int)
    for group in grouped.values():
        pairs=[]
        for r in group:
            e=events.get((r['did'],r['tid']))
            new=e['scores'][m] if e else r['labels']
            old=r['labels']
            pairs.append([[s[k] for k in ('em','ex','ts')] for s in (new,old)])
            totals['turn_wins']+=new['ts'] and not old['ts']
            totals['turn_losses']+=old['ts'] and not new['ts']
        a,b=np.array(pairs,int).transpose(1,0,2)
        x=np.r_[a.sum(0),a.all(0)]
        y=np.r_[b.sum(0),b.all(0)]
        totals['dialogue_wins']+=x[5]>y[5]
        totals['dialogue_losses']+=x[5]<y[5]
        total+=np.r_[x,len(a),1]
        per_db[group[0]['db']]+=np.r_[x-y,len(a),1]
    dbs=np.array(list(per_db.values()))
    rng=np.random.default_rng(418)
    boot=rng.multinomial(len(dbs),[1/len(dbs)]*len(dbs),size=10000)@dbs
    ci=np.percentile(100*boot[:,:6]/boot[:,6:].repeat(3,axis=1),[2.5,97.5],axis=0).T
    return dict(score=(100*total[:6]/total[6:].repeat(3)).tolist(),ci=ci.tolist(),
                counts={k:int(v) for k,v in totals.items()},db_im_net={db:int(v[5]) for db,v in per_db.items() if v[5]})


def main():
    report={}
    for split in ('train','dev'):
        report[split]={}
        for ds in ('sparc','cosql'):
            panel=read(OUT/f'panel_{split}_{ds}.json')
            with ProcessPoolExecutor(6) as pool:
                cases=list(pool.map(annotate,[(split,ds,e) for e in panel]))
            write(OUT/f'cases_{split}_{ds}.json',cases)
            idx={(e['did'],e['tid']):e for e in cases}
            groups=defaultdict(list)
            for r in rows(split,ds):groups[r['did']].append(r)
            fail=[g for g in groups.values() if any(not r['labels']['ts'] for r in g)]
            if split=='dev':
                write(OUT/f'failed_dialogues_{ds}.json',fail)
            metrics={m:summarize(groups,idx if m!='base' else {},m) for m in ('base','nullguard','difference','independent','confirmed')}
            report[split][ds]=dict(n=len(panel),confirmed=sum(e['confirmed'] for e in cases),metrics=metrics,
                                   failed_dialogues=len(fail))
            print(split,ds,[(m,np.round(s['score'],2)[[2,5]].tolist(),s['counts']) for m,s in metrics.items()],flush=True)
    write(OUT/'report.json',report)


if __name__=='__main__':
    main()
