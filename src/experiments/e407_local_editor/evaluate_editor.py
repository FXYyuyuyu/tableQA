import copy
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from common import *
sys.path.insert(0,str(EXPS/'e404_blind_followup'))
from evaluate import truth, compare
sys.path.insert(0,str(ARCH))
from evaluate_full import E,V


def inputs():
    tables, jobs = {}, set()
    split={(d['ds'],d['did']):d for d in read(OUT/'panel.json')}
    for ds in SETS:
        raw={}
        with (ARCH/f'dialogs_{ds}.jsonl').open() as f:
            for d in map(json.loads,f):
                if (ds,d['did']) not in split:
                    continue
                for j,t in enumerate(d['turns']):
                    raw[d['did'],j]=[c['pred_sql'] for c in t['arms']['independent']['chains']]
        trajectories={(did,arm): read(OUT/'trajectories'/f'{ds}-{did}-{arm}.json')
                      for s,did in split if s==ds for arm in ARMS}
        ref={(r['did'],r['tid']):r for r in read(ARCH/f'selected_{ds}_independent.json')}
        fresh={did:read(OUT/'original'/f'{ds}-{did}.json') for s,did in split
               if s==ds and split[s,did]['split']=='test'}
        seq=[]
        for idx,t in enumerate(read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')):
            did,j=str(t['did']),t['tid']
            if (ds,did) not in split:
                continue
            panel=split[ds,did]; r=panel['turns'][j]; original=raw[did,j]
            edits={a:trajectories[did,a][j] for a in ARMS}
            seed_raw=original[r['slot']]
            props={a:x['sql'] if x['reason']=='edit' else seed_raw for a,x in edits.items()}
            fresh_sql=fresh[did][j]['sql'] if did in fresh else original[2]
            sources={s:(ds,s,t['gold'],t['db']) for s in set(original+list(props.values())+[fresh_sql])}
            jobs.update(sources.values())
            seq.append(dict(t=t,idx=idx,source=sources,orig=original,props=props,edits=edits,
                            fresh=fresh_sql,ref=ref[did,j],seed=seed_raw,offered=r['seed'],votes=r['votes'],split=panel['split']))
        tables[ds]=seq
    return tables,jobs


def features(item,arm,cache):
    packet=lambda s:cache[item['source'][s]]['value']
    def sig(p):
        e=p['executions'].get(p['sql'])
        return e['sig'] if e else None
    x=item['edits'][arm]
    q=words(item['t']['q'])
    tokens=set(words(x['field'].split('.')[-1].replace('_',' ')).split())
    return [item['votes']/6,x['action']=='filter',x['action']=='projection',x['action']=='other',
            x['quote'].casefold() in item['t']['q'].casefold(),
            bool(tokens & set(q.split())),bool(tokens & set(words(x['quote']).split())),
            sig(packet(item['seed']))!=sig(packet(item['props'][arm]))]


def annotate(tables,cache):
    X,y=[],[]
    for seq in tables.values():
        for item in seq:
            for arm in ARMS:
                if item['edits'][arm]['reason']!='edit':
                    continue
                feat=features(item,arm,cache)
                item.setdefault('feature',{})[arm]=feat
                if item['split']!='cal':
                    continue
                def ts(s):
                    p=cache[item['source'][s]]['value']
                    return p['labels'][p['sql']]['normal']['ts']
                a,b=ts(item['props'][arm]),ts(item['seed'])
                if a!=b:
                    X.append(feat);y.append(int(a))
    classifier=None
    if len(set(y))==2:
        classifier=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(X,y)
    for seq in tables.values():
        for item in seq:
            item['admit']={}
            for arm,feat in item.get('feature',{}).items():
                item['admit'][arm]=float(classifier.predict_proba([feat])[0,1]) if classifier else 1.
    return dict(n=len(y),positive=sum(y),fit=classifier is not None)


def gather_labels(jobs):
    cache=pickle.loads((ARCH/'candidate_cache.pkl').read_bytes())
    em=pickle.loads((ARCH/'em_cache.pkl').read_bytes())
    extra=OUT/'extra_labels.pkl'
    if extra.exists():
        a,b=pickle.loads(extra.read_bytes());cache.update(a);em.update(b)
    with ProcessPoolExecutor(6,initializer=E.B.init_worker) as pool:
        new=dict(pool.map(E.job_worker,sorted(jobs-cache.keys())))
        cache.update(new)
        issues=[(k,cache[k]['error']) for k in jobs if cache[k]['error']]
        if issues:
            raise ValueError(issues[:2])
        ej={(cache[k]['value']['sql'],k[2],k[3]) for k in jobs}
        new_em=dict(pool.map(V.em_worker,sorted(ej-em.keys())))
        em.update(new_em)
        assert all(not em[k]['error'] for k in ej)
    if not extra.exists():
        extra.write_bytes(pickle.dumps((new,new_em)))
    return cache,em


def replay(seq,S,cache,em):
    names=['base','fresh','copy',*ARMS,*[a+'_guard' for a in ARMS]]
    events=[dict(did=i['t']['did'],tid=i['t']['tid'],db=i['t']['db'],arms={}) for i in seq]
    for name in names:
        table=[]
        for item in seq:
            t=item['t'];db=t['db'];gold=t['gold']
            raw=item['orig'].copy()
            arm=name.split('_')[0]
            if name=='fresh':
                raw[2]=item['fresh']
            elif name=='copy':
                raw[2]=item['seed']
            elif arm in ARMS:
                veto=name.endswith('_guard') and item['admit'].get(arm,1.)<.5
                raw[2]=item['seed'] if veto else item['props'][arm]
            candidates=[]
            for k,s in enumerate(raw):
                p=cache[item['source'][s]]['value'];sql=p['sql']
                if s==item['seed']:
                    assert sql==item['offered']
                for query,e in p['executions'].items():
                    S._E[db,query]=e
                lab=dict(p['labels'][sql]['normal'],em=em[sql,gold,db]['value'])
                candidates.append(dict(slot=k,raw=s,sql=sql,r4=p['r4'],ok=lab['ts'],labels=lab))
            table.append(dict(t,cands=candidates))
        S.set_ctx(table)
        selector=V.C.Selector(S)
        for t,item,event in zip(table,seq,events):
            selector.index=item['idx']
            chosen=selector.choose(t)
            if name=='base':
                ref=item['ref']
                assert (chosen['slot'],chosen['sql'],chosen['labels'])==(ref['slot'],ref['sql'],ref['labels'])
            c=t['cands'][2]
            event['arms'][name]=dict(labels=chosen['labels'],coverage=any(x['ok'] for x in t['cands']),
                                      slot=c['labels'],winner_slot=chosen['slot'],sql=chosen['sql'])
    return events


def metrics(events):
    groups=defaultdict(list)
    for r in events:groups[r['did']].append(r)
    dbs=np.array([rs[0]['db'] for rs in groups.values()])
    names=list(events[0]['arms'])
    values={a:np.array([truth([r['arms'][a]['labels'] for r in rs]) for rs in groups.values()]) for a in names}
    pairs=[(a,'base') for a in names]+[(a,'fresh') for a in ('copy',*ARMS,'local_guard')]+[('local','rewrite'),('local','masked'),('local','copy'),('local_guard','local')]
    ans={}
    for a,b in pairs:
        x,y=values[a],values[b]
        stats=compare(x,y,dbs)
        c=Counter()
        for r in events:
            first=r['arms'][a];second=r['arms'][b]
            aa=first['labels']['ts'];bb=second['labels']['ts']
            ca=first['coverage'];cb=second['coverage']
            c['coverage']+=ca;c['coverage_gain']+=ca and not cb;c['coverage_loss']+=cb and not ca
            c['turn_wins']+=aa and not bb;c['turn_losses']+=bb and not aa
            c['new_and_selected']+=ca and not cb and aa
        delta=x[:,5]-y[:,5]
        net=np.array([delta[dbs==d].sum() for d in set(dbs)])
        slots=np.array([truth([r['arms'][a]['slot'] for r in rs]) for rs in groups.values()])
        stats.update(counts=c,dialog_wins=int((delta>0).sum()),dialog_losses=int((delta<0).sum()),
                     databases_wtl=[int((net>0).sum()),int((net==0).sum()),int((net<0).sum())],
                     slot_scores=compare(slots,slots,dbs)['score'])
        ans[a+'-'+b]=stats
    return ans


def main():
    tables,jobs=inputs()
    cache,em=gather_labels(jobs)
    fit=annotate(tables,cache)
    ns=E.load_frozen()
    out=dict(calibration=fit,datasets={})
    for ds,seq in tables.items():
        seq=[i for i in seq if i['split']=='test']
        events=replay(seq,ns[ds]['S'],cache,em)
        for item,event in zip(seq,events):
            event['evidence_admission']=item['admit']
        write(OUT/f'paired_{ds}.json',events)
        out['datasets'][ds]=metrics(events)
        print(ds,len(seq),'complete',flush=True)
    write(OUT/'report.json',out)


if __name__=='__main__':
    main()
