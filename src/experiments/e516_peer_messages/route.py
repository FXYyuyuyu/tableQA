import hashlib,pickle,sqlite3
from collections import defaultdict
from common516 import X,HERE,read,save
from messages import groups,fmt
def bucket(n,status):return (min(n,5),status)
def targets(gs,states):
    for k in range(7):
        peers=[(len([i for i in g if i!=k]),[i for i in g if i!=k]) for g in gs if any(i!=k for i in g)]
        if not peers:continue
        n,g=min(peers,key=lambda p:(-p[0],p[1][0]))
        if n<3 or states[g[0]]!='nonempty' or any(k in z and g[0] in z for z in gs):continue
        yield k,g[0],bucket(n,states[k])
def make(ds,cache):
    cal=defaultdict(lambda:[0,0,0])
    train=read(next(X.glob(f'e498*/features_train_{ds}.json')))
    for r,nxt in zip(train,train[1:]):
        if not nxt['tid']:continue
        gs=[g['slots'] for g in r['g']];states=['error']*7
        for g in r['g']:
            for k in g['slots']:states[k]='empty' if g['empty'] else 'nonempty'
        for k,d,b in targets(gs,states):
            c=cal[k,b];c[0]+=1;c[1]+=r['flags'][d];c[2]+=r['flags'][k]
    rows=read(HERE/f'pools_{ds}.json');dev=read(next(X.glob(f'e498*/features_dev_{ds}.json')))
    stats=read(HERE/f'replay_{ds}.json');audit={a:[] for a in ('q4b','independent')};allitems=[]
    for a,z in audit.items():
        archived=[r for r in stats if r['mode']==a]
        for i,r in enumerate(rows):
            if not r['tid']:continue
            prev=rows[i-1];ss=prev[a];infos=[cache.get((s,prev['db'])) for s in ss]
            gs=archived[i-1]['groups'];states=['error' if x is None else 'nonempty' if x['n'] else 'empty' for x in infos]
            options=[]
            for k,d,b in targets(gs,states):
                n,good,own=cal[k,b]
                p=(good+1)/(n+2);q=(own+1)/(n+2)
                if n>=12 and p>=.6 and p>q:options.append((p-q,-k,k,d,p,q,n))
            if not options:continue
            _,_,k,d,p,q,n=max(options);flags=archived[i-1]['flags']
            z.append(dict(i=i,k=k,d=d,donor=flags[d],own=flags[k],p=p,q=q,ref=dev[i]['ref'],n=n))
            if a!='q4b':continue
            with sqlite3.connect((X.parents[1]/'data'/ds/'database'/r['db']/(r['db']+'.sqlite')).resolve().as_uri()+'?mode=ro',uri=True) as con:
                schema=[s for s, in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            allitems.append(dict(i=i,k=k,d=d,did=r['did'],tid=r['tid'],ref=dev[i]['ref'],p=p,q=q,db=r['db'],ctx=dict(schema=schema,questions=[x['q'].rsplit('|',1)[-1] for x in rows[i-r['tid']:i+1]],your_previous_sql=ss[k]),msgs=dict(blind=None,private=fmt(infos[k]),peer=fmt(infos[d]))))
    seen=set();selected=[]
    for item in sorted(allitems,key=lambda x:(not x['ref'],hashlib.sha256(f"516fork {ds} {x['i']}".encode()).digest())):
        if item['did'] in seen:continue
        seen.add(item['did']);selected.append(item)
        if len(seen)==12:break
    save(HERE/f'route_{ds}.json',audit);save(HERE/f'fork_{ds}.json',selected)
    print(ds,len(allitems),len(selected),flush=True)
if __name__=='__main__':
    cache={}
    for pat in ('e396*/history/work_cache.pkl','e473*/evaluation_q4b/work_cache.pkl'):
        work=pickle.load(open(next(X.glob(pat)),'rb'))
        cache.update({k[1]:v['value'] for k,v in work.items() if k[0]=='execute' and not v['error']})
    for ds in ('sparc','cosql'):make(ds,cache)
