from online import ARMS,H,X,read,write,ARGS,groups,suffix
import pickle,sys
from concurrent.futures import ProcessPoolExecutor
from score491 import prepare,ARCHIVE,frozen_system,score_job,select_rows,snapshots,chains,sqls
sys.path.insert(0,str(next(X.glob('e492_*'))))
from report492 import paired
def run(ds):
    methods=list(ARMS)
    if '--native' in ARGS:methods+=['swap_'+a for a in ARMS]
    panel={r['i']:r for r in read(H/f'panel_{ds}{suffix()}.json')['rows']}
    ids={r['did'] for r in panel.values()}
    archive=read(next(X.glob('e422*/paired_train_'+ds+'.json')))
    cal=read(next(X.glob('e448*/calibration_'+ds+'.json')))
    meta=read(next(X.glob('e383*/pool_'+ds+'_scoped_values.json')))
    history={d['did']:[sqls(chains(t)) for t in d['turns']] for d in snapshots(ds) if d['did'] in ids}
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system();inputs=[];aux={};jobs=set();known={}
    for i,(r,ref,c) in enumerate(zip(meta,archive,cal)):
        if r['did'] not in ids:continue
        db,g=r['db'],r['gold'];base=history[r['did']][r['tid']]
        seq={a:list(base) for a in ('archive',*methods)}
        for s,v in zip(c['sqls'],c['flags']):known['train',ds,db,s,g]=v
        known['train',ds,db,ref['sql'],g]=ref['after']['ts']
        if i in panel:
            aux[i]={}
            for a in ARMS:
                raw=read(H/'requests'/ds/(panel[i]['requests'][a]+'.json'))['sql']
                seq[a].append(raw)
                if 'swap_'+a in seq:seq['swap_'+a][6]=raw
                key=(ds,raw,g,db)
                if key not in cache:cache[key]=prepare((ds,db,raw))[1]
                s=cache[key]['value']['sql']
                aux[i][a]=s;jobs.add(('train',ds,db,s,g))
        inputs.append((i,r,seq))
    scored=select_rows(ds,inputs,set(),('archive',*methods),cache,{ds:{'S':system}},archive)
    for o in scored:
        for a in methods:jobs.add(('train',ds,o['db'],o['arms'][a]['chosen'],o['gold']))
    with ProcessPoolExecutor(6) as pool:
        for k,v in pool.map(score_job,sorted(jobs-known.keys()),chunksize=1):known[k]=v['ts']
    rows=[dict(did=r['did'],base=r['after']['ts'],**{a:r['after']['ts'] for a in methods}) for r in archive];events=[]
    for (i,r,_),o in zip(inputs,scored):
        for a in methods:rows[i][a]=known['train',ds,r['db'],o['arms'][a]['chosen'],r['gold']]
        if i in aux:
            prev=cal[i-1];pg=groups(ds,r['db'],prev['sqls'])
            special=not prev['flags'][pg[0][0]] and prev['flags'][pg[1][0]]
            events.append(dict(i=i,did=r['did'],tid=r['tid'],previous_special=special,covered=any(cal[i]['flags']),aux={a:known['train',ds,r['db'],s,r['gold']] for a,s in aux[i].items()},final=rows[i],sql=aux[i]))
    scores={a:paired(rows,'base',a) for a in methods}
    if '--native' in ARGS:
        for a,b in [('swap_first','swap_both'),('swap_blind','swap_both')]:scores[b+'_vs_'+a]=paired(rows,a,b)
    for a,b in [('blind','first'),('first','both'),('blind','both')]:scores[b+'_vs_'+a]=paired(rows,a,b)
    write(H/f'online_{ds}{suffix()}.json',dict(scores=scores,events=events))
    print(scores)
if __name__=='__main__':run(ARGS[0])
