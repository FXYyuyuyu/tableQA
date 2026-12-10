import json,pickle
from collections import defaultdict
from common516 import HERE,X,read,save
from messages import groups
from route import targets

def frames(ds,split,cache):
    out=[]
    if split=='train':
        meta={(str(r['did']),r['tid']):r for r in read(next(X.glob(f'e383*/pool_{ds}_scoped_values.json')))}
        docs=(json.loads(l) for l in open(next(X.glob(f'e392*/dialogs_{ds}.jsonl'))))
    else:
        pools={ (r['did'],r['tid']):r for r in read(HERE/f'pools_{ds}.json')}
        flags={(r['did'],r['tid'],r['mode']):r['flags'] for r in read(HERE/f'replay_{ds}.json')}
        docs=(read(p) for p in sorted((next(X.glob('e396_*'))/ds).glob('*.json')) if p.stem.isdigit())
    for d in docs:
        if len(d['turns'])<2:continue
        did=str(d['did']);db=d['db'];arms=d['turns'][0]['arms']
        same=all((a['pred_sql'],a['response'])==(b['pred_sql'],b['response']) for a,b in zip(arms['independent']['chains'],arms['shared_all']['chains']))
        if not same:continue
        def vals(t,a):
            if split=='dev':
                vals=[cache.get((sql,db)) for sql in pools[did,t][a]]
                return [v['sig'] if v else None for v in vals],flags[did,t,a]
            vals=[cache[ds,c['pred_sql'],meta[did,t]['gold'],db]['value'] for c in d['turns'][t]['arms'][a]['chains']]
            valsig=[v['executions'].get(v['sql']) for v in vals]
            return [s['sig'] if s else None for s in valsig],[v['labels'][v['sql']]['normal']['ts'] for v in vals]
        prev,was=vals(0,'independent');ind,ok=vals(1,'independent');shared,now=vals(1,'shared_all')
        states=['error' if s is None else 'nonempty' if s[0] else 'empty' for s in prev]
        out.append(dict(did=did,db=db,prev=prev,was=was,ind=ind,old=ok,shared=shared,new=now,states=states,actual=arms['shared_all']['winner']))
    return out
def fit(tr):
    cal=defaultdict(lambda:[0,0,0])
    for r in tr:
        for k,d,b in targets(groups(r['prev']),r['states']):
            n=cal[k,b];n[0]+=1;n[1]+=r['was'][d];n[2]+=r['was'][k]
    return cal
def replay(rows,cal):
    out=[]
    for r in rows:
        gs=groups(r['prev']);rs=[];actual=r['actual'];base=groups(r['ind']);base=bool(base and r['old'][base[0][0]])
        for k,d,b in targets(gs,r['states']):
            n,yy,xx=cal.get((k,b),(0,0,0));p=(1+yy)/(2+n);q=(1+xx)/(2+n)
            if actual is None or actual==k or r['prev'][d]!=r['prev'][actual]:continue
            if r['states'][k]=='nonempty' and any(k in g and len(g)>=2 for g in gs):continue
            if n>=12 and p>=.60 and p>q:rs.append((q-p,k))
        ks=[k for _,k in sorted(rs)[:2]];first=groups(r['ind'],[k for k in range(7) if k not in ks]);weak=len(first)>=2 and len(first[0])-len(first[1])<=1
        row=dict(did=r['did'],base=base,base_cov=any(r['old']),eligible=len(ks))
        for a,slots in [('always',ks),('wave',ks if weak else [])]:
            sig=r['ind'][:];ys=r['old'][:]
            for k in slots:sig[k]=r['shared'][k];ys[k]=r['new'][k]
            g=groups(sig);row[a]=bool(g and ys[g[0][0]]);row[a+'_slots']=len(slots);row[a+'_cov']=any(ys)
        out.append(row)
    return out
if __name__=='__main__':
    arch=pickle.load(open(next(X.glob('e392*/candidate_cache.pkl')),'rb'))
    dev={k[1]:v['value'] for k,v in pickle.load(open(next(X.glob('e396*/history/work_cache.pkl')),'rb')).items() if k[0]=='execute' and not v['error']}
    for ds in ('sparc','cosql'):
        tr=frames(ds,'train',arch);te=frames(ds,'dev',dev);dbs=sorted({r['db'] for r in tr});cv=[]
        for i in range(5):
            val=set(dbs[i::5]);cv+=replay([r for r in tr if r['db'] in val],fit([r for r in tr if r['db'] not in val]))
        save(HERE/f'waves_{ds}.json',dict(oof=cv,dev=replay(te,fit(tr))))
