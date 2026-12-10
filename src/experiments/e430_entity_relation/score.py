"""Replay the three seven-slot arms on the same training dialogues and score all submitted SQL."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import pickle
import subprocess
import sys

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
ARCH=EXPS/'e392_history_factorial'
sys.path.insert(0,str(ARCH))
from evaluate_full import E,V
sys.path.insert(0,str(EXPS/'e422_observed_exclusion'))
from guard import submit
from bounded_match import compare_pair
ROOT=EXPS.parents[1]
SUITES=EXPS/'e278_train_testsuite'
MODES=('base','plain','relation')


def read(path):
    return json.loads(path.read_text())


def collect(ds):
    panel={p['did']:p for p in read(OUT/f'panel_{ds}.json')}
    archive={r['did']:r for r in map(json.loads,(ARCH/f'dialogs_{ds}.jsonl').open()) if r['did'] in panel}
    outputs={did:read(OUT/'dialogs'/f'{ds}-{did}.json') for did in panel}
    reference={(r['did'],r['tid']):r for r in read(ARCH/f'selected_{ds}_independent.json')}
    seq=[]
    for idx,t in enumerate(read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')):
        did,j=t['did'],t['tid']
        if did not in panel:continue
        old=archive[did]['turns'][j]['arms']['independent']['chains']
        assert all(s['question']==t['q']==panel[did]['qs'][j] for s in old)
        seq.append((idx,t,[s['pred_sql'] for s in old],outputs[did][j],reference[did,j]))
    return seq


def suites(dbs):
    missing=[db for db in sorted(dbs) if not list((SUITES/'suite_train'/db).glob('*.sqlite'))]
    need=[db for db in missing if len(list((OUT/'suite_extra'/db).glob('*.sqlite')))!=40]
    if need:
        subprocess.run([sys.executable,str(SUITES/'gen.py'),'train','40',str(OUT/'suite_extra'),','.join(need)],check=True)
    for db in dbs: suite(db)


@lru_cache(None)
def suite(db):
    paths=sorted((SUITES/'suite_train'/db).glob('*.sqlite')) or sorted((OUT/'suite_extra'/db).glob('*.sqlite'))
    assert len(paths)==40,db
    return paths


def score_sql(key):
    ds,sql,gold,db=key
    p,r=E.normalize(sql),E.normalize(gold)
    first=E.R/f'data/{ds}/database'/db/(db+'.sqlite')
    def matches(path):
        if not p.strip():return False
        same=compare_pair(path,p,r,'order by' in r.lower())
        if same is None:raise TimeoutError(str(path))
        return bool(same)
    ex=matches(first)
    ts=ex and all(matches(s) for s in suite(db))
    _,em=V.em_worker((sql,gold,db))
    assert not em['error'],(key,em)
    return key,dict(em=bool(em['value']),ex=ex,ts=ts)


def replay(ds,seq,selector_module,cache):
    events=[dict(did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],outputs=out,arms={})
            for _,t,_,out,_ in seq]
    for mode in MODES:
        table=[]
        for _,t,old,out,ref in seq:
            raw=old.copy()
            if mode!='base':raw[1]=out[mode]['sql']
            candidates=[]
            for k,s in enumerate(raw):
                pkt=cache[ds,s,t['gold'],t['db']]['value']
                for query,res in pkt['executions'].items():selector_module._E[t['db'],query]=res
                candidates.append(dict(slot=k,raw=s,sql=pkt['sql'],r4=pkt['r4']))
            table.append(dict(t,cands=candidates))
        selector_module.set_ctx(table)
        selector=V.C.Selector(selector_module)
        state=None
        for item,event,t in zip(seq,events,table):
            selector.index=item[0]
            c=selector.choose(t)
            if mode=='base':assert (c['slot'],c['sql'])==(item[4]['slot'],item[4]['sql'])
            if not t['tid']:state=None
            sql,state,reason=submit(t['q'],c['sql'],ROOT/'data'/ds/'database'/t['db']/(t['db']+'.sqlite'),state)
            event['arms'][mode]=dict(sql=sql,selected=c['slot'],candidates=[c['sql'] for c in t['cands']],guard=reason)
    return events


def summarize(events,labels,ds):
    import numpy as np
    groups=defaultdict(list)
    for e in events:
        groups[e['did']].append(e)
        def lookup(sql):
            return labels[ds,sql,e['gold'],e['db']]
        for mode,a in e['arms'].items():
            a['final']=lookup(a['sql'])
            a['slots']=[lookup(s)['ts'] for s in a['candidates']]
            if mode!='base':
                e['outputs'][mode]['labels']=lookup(e['outputs'][mode]['sql'])
    result={}
    for mode in MODES:
        info=Counter()
        for e in events:
            a=e['arms'][mode]
            if mode!='base':
                out=e['outputs'][mode]
                info.update(offered=out['offered'],used=out['used'],single_helped_empty=out['labels']['ts'] and not any(e['arms']['base']['slots']))
            base=e['arms']['base']
            info.update(coverage=bool(any(a['slots'])),new_coverage=any(a['slots']) and not any(base['slots']),
                        lost_coverage=any(base['slots']) and not any(a['slots']),
                        new_and_submitted=any(a['slots']) and not any(base['slots']) and a['final']['ts'])
        result[mode]=info
    def flags(e,arm):
        section,name=arm.split('/')
        return e['arms'][name]['final'] if section=='system' else e['outputs'][name]['labels']
    summaries={}
    pairs=[('single/relation','single/plain'),('system/plain','system/base'),('system/relation','system/base'),
           ('system/relation','system/plain')]
    for new,base in pairs:
        vals=[];refs=[];dbs=[];tw=tl=0
        for g in groups.values():
            dbs.append(g[0]['db'])
            for arm,table in [(new,vals),(base,refs)]:
                matrix=np.array([[flags(e,arm)[k] for k in ('em','ex','ts')] for e in g],int)
                table.append(np.r_[matrix.sum(0),matrix.all(0),len(g),1])
            for e in g:
                delta=int(flags(e,new)['ts'])-int(flags(e,base)['ts']);tw+=delta==1;tl+=delta==-1
        a,b=np.array(vals),np.array(refs)
        dv=a-b;all_dbs=sorted(set(dbs))
        blocks=np.array([dv[np.array(dbs)==db].sum(0) for db in all_dbs])
        sizes=np.array([a[np.array(dbs)==db,6:].sum(0) for db in all_dbs])
        draw=np.random.default_rng(430).multinomial(len(blocks),[1/len(blocks)]*len(blocks),size=10000)
        ci=np.percentile(100*(draw@blocks[:,:6])/np.repeat(draw@sizes,3,axis=1),[2.5,97.5],axis=0).T
        def metrics(array):
            total=array.sum(0);return (100*total[:6]/np.repeat(total[6:],3)).tolist()
        summaries[new+' vs '+base]=dict(new=metrics(a),base=metrics(b),turns=[tw,tl],
            dialogues=[int((dv[:,5]>0).sum()),int((dv[:,5]<0).sum())],ci=ci.tolist())
    return dict(dialogues=len(groups),turns=len(events),databases=len(set(e['db'] for e in events)),arms=result,pairs=summaries)


if __name__=='__main__':
    seq={ds:collect(ds) for ds in ('sparc','cosql')}
    suites({t['db'] for items in seq.values() for _,t,*_ in items})
    cache=pickle.loads((ARCH/'candidate_cache.pkl').read_bytes())
    pending={(ds,s,t['gold'],t['db']) for ds,items in seq.items() for _,t,old,out,_ in items
             for s in [*old,*(o['sql'] for o in out.values())]}-cache.keys()
    extra=OUT/'prepared.pkl'
    if extra.exists():cache.update(pickle.loads(extra.read_bytes()))
    with ProcessPoolExecutor(6,initializer=E.B.init_worker) as pool:
        prepared=dict(pool.map(E.job_worker,sorted(pending-cache.keys())))
    cache.update(prepared)
    assert all(not cache[k]['error'] for k in pending)
    extra.write_bytes(pickle.dumps({k:cache[k] for k in pending}))
    modules=E.load_frozen()
    results={}
    for ds,items in seq.items():
        events=replay(ds,items,modules[ds]['S'],cache)
        jobs={(ds,s,e['gold'],e['db']) for e in events for a in e['arms'].values()
              for s in [a['sql'],*a['candidates'],*(o['sql'] for o in e['outputs'].values())]}
        with ProcessPoolExecutor(8) as pool: labels=dict(pool.map(score_sql,sorted(jobs),chunksize=3))
        results[ds]=summarize(events,labels,ds)
        (OUT/f'paired_{ds}.json').write_text(json.dumps(events))
        print(ds,results[ds]['pairs'],flush=True)
    (OUT/'report.json').write_text(json.dumps(results,indent=2))
