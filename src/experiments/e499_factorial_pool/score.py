import subprocess
from collections import Counter,defaultdict
from run import *
from run import signature as original_signature
def signature(ds,db,sql):
    try:return original_signature(ds,db,sql)
    except sqlite3.Warning:return None
def score(ds,split,suffix=''):
    source='dev' if split=='natural' else split
    panel=read(H/f'panel_{split}_{ds}{suffix}.json');_,base,pool,meta=sources(ds,source)
    feat=read(next(X.glob('e498*/features_'+source+'_'+ds+'.json')))
    if split!='natural' and not suffix:
        extra=read(H/f'panel_{split}_{ds}_views.json');assert extra['rows']==panel['rows'];panel['keys']+=extra['keys']
    records=[(i,a,read(H/'cache'/(key+'.json'))) for i,a,key in panel['keys']]
    repair=H/f'raw_{split}_{ds}{suffix}.json';raw=json.dumps([(rec['sql'],base[i]['db']) for i,a,rec in records])
    valid=repair.exists() and repair.read_text()==raw and repair.with_suffix('.fixed').exists()
    repair.write_text(raw)
    if not valid:subprocess.run([sys.executable,str(H/'fix.py'),str(repair),ds],check=True)
    fixed=read(repair.with_suffix('.fixed'));jobs=H/f'jobs_{split}_{ds}{suffix}.json';keys=[(source,ds,base[i]['db'],s,meta[i]['gold']) for (i,a,v),s in zip(records,fixed)]
    jobs.write_text(json.dumps(sorted(set(k for k in keys if k[3]))))
    if not jobs.with_suffix('.labels').exists() or {tuple(k) for k,v in read(jobs.with_suffix('.labels'))}!=set(k for k in keys if k[3]):subprocess.run([sys.executable,str(next(X.glob('e495*/labels.py'))),str(jobs)],check=True)
    grades={tuple(k):v for k,v in read(jobs.with_suffix('.labels'))}
    out=defaultdict(dict)
    for (i,a,rec),s,key in zip(records,fixed,keys):
        b=base[i];v=signature(ds,b['db'],s);rawsig=[signature(ds,b['db'],x) for x in pool[i]['sqls']]
        flags=feat[i]['flags'];y=bool(grades.get(key,False))
        out[i][a]=dict(sql=s,y=y,cut=rec['finish']=='length',samewrong=sum(v is not None and v==sig and not ok and not y for sig,ok in zip(rawsig,flags)))
    panelrows={r['i']:r for r in panel['rows']};counts=defaultdict(Counter)
    for i,arms in out.items():
        b=base[i];old=b['after']['ts'];cat=panelrows[i]['cat'];orig=signature(ds,b['db'],b['sql'])
        sqls=pool[i]['sqls'];oldgroups=[signature(ds,b['db'],s) for s in sqls];votes=Counter(s for s in oldgroups if s is not None)
        armsets={a:[a] for a in arms}
        if '0010' in arms and '1111' in arms:armsets['pair']=['0010','1111']
        for a,subset in armsets.items():
            c=counts[a];c['n']+=1;c['correct']+=any(arms[z]['y'] for z in subset);c['newcover']+=cat=='blind' and any(arms[z]['y'] for z in subset)
            c[cat+'_correct']+=any(arms[z]['y'] for z in subset)
            c['length']+=sum(arms[z]['cut'] for z in subset);c['samewrong']+=sum(arms[z]['samewrong'] for z in subset)
            augmented=votes.copy();new={}
            for z in subset:
                sig=signature(ds,b['db'],arms[z]['sql'])
                if sig is not None:
                    augmented[sig]+=1;new.setdefault(sig,arms[z]['y'])
            submitted=old
            if orig in votes and votes[orig]==max(votes.values()) and augmented[orig]<max(augmented.values()):
                winners=[sig for sig,n in augmented.items() if n==max(augmented.values())]
                if len(winners)==1:
                    s=winners[0];submitted=feat[i]['flags'][oldgroups.index(s)] if s in oldgroups else new[s]
            c['win']+=submitted and not old;c['loss']+=old and not submitted
            for z in subset:arms[z].setdefault('submission',{})[a]=submitted
    (H/f'result_{split}_{ds}{suffix}.json').write_text(json.dumps(dict(counts=counts,rows=out),indent=1))
if __name__=='__main__':score(*sys.argv[1:])
