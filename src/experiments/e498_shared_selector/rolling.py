"""Feed the actual ensemble submission back into the next selector decision."""
from evaluate import stats,summarize,GroupKFold
from build import *
from replay import choose
def run(ds,split):
    train=read(HERE/f'features_train_{ds}.json')
    rows=read(HERE/f'features_{split}_{ds}.json')
    matrices={}
    if split=='train':
        for tr,te in GroupKFold(5).split(train,groups=[r['db'] for r in train]):
            matrix=stats([train[i] for i in tr])[0]
            for i in te:matrices[train[i]['db']]=matrix
    else:
        dbs={r['db'] for r in rows}
        matrix=stats([r for r in train if r['db'] not in dbs])[0]
        matrices=dict.fromkeys(dbs,matrix)
    _,base,pool,meta=sources(ds,split)
    seed={e['i']:e['picks'].get('current_unstratified') for e in read(next(X.glob('e496*/edit_'+split+'_'+ds+'.json')))['events']}
    out=[];changed=0;events=[]
    for i,r in enumerate(rows):
        cs=r['g'];bi=r['bi'];db=r['db'];mat=matrices[db];sqls=pool[i]['sqls'];q=meta[i]['q']
        if not r['tid']:prior=None;words=[]
        k=seed.get(i);bs=base[i]['sql'];inc=bs if k is None else sqls[k]
        c=choose(ds,db,q,inc,sqls,prior,True,' '.join(words)) if r['tid'] else None
        active=k if c is None else c
        penalty=None
        if r['tid'] and bi>=0 and len(cs[bi]['slots'])==len(cs[0]['slots']):
            scores=[len(z['slots'])-sum(mat[a,b] for a,b in itertools.combinations(z['slots'],2)) for z in cs]
            j=max(range(len(cs)),key=scores.__getitem__)
            if scores[j]>scores[bi]+1e-8:penalty=cs[j]['slots'][0]
        slot=penalty if active is None else active
        frozen=penalty if r['anchor'] is None else r['anchor']
        def sql(k):return bs if k is None else sqls[k]
        def ts(k):return r['base'] if k is None else r['flags'][k]
        prior=sql(slot);words.append(q);changed+=int(prior!=sql(frozen))
        if prior!=sql(frozen):events.append(dict(did=r["did"],tid=r["tid"],db=db,question=q,frozen=sql(frozen),rolling=prior))
        out.append(dict(db=db,did=r['did'],tid=r['tid'],base=ts(frozen),rolling=ts(slot),original=r['base']))
    scores=summarize(out);vs=summarize([dict(did=r['did'],db=r['db'],tid=r['tid'],base=r['original'],rolling=r['rolling']) for r in out])
    (HERE/f'rolling_{split}_{ds}.json').write_text(json.dumps(dict(changed_sql=changed,events=events,vs_fixed=scores['rolling'],vs_original=vs['rolling'])))
if __name__=='__main__':run(*sys.argv[1:])
