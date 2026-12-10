import pickle
from collections import defaultdict
from common516 import HERE,X,read,save
def features(curr,prev):
    gs=curr['g']
    if not curr['tid'] or len(gs)<2 or len(gs[0]['slots'])-len(gs[1]['slots'])>1:return []
    last={}
    for g in prev['g']:
        for k in g['slots']:last[k]=(not g['empty'],len(g['slots'])-1)
    result=[]
    for j in range(2):
        g=gs[j];slots=g['slots'];n=len(slots);gap=n-len(gs[1-j]['slots'])
        healthy=sum(last.get(k,(0,0))[0] for k in slots)/n
        peers=sum(last.get(k,(0,0))[1] for k in slots)/n
        own_bin=0 if healthy==0 else 2 if healthy==1 else 1
        peer_bin=0 if peers<2 else 1 if peers<4 else 2
        one=(n,gap,bool(g['empty']));two=one+(own_bin,)
        result.append(([one,two,two+(peer_bin,)],bool(curr['flags'][slots[0]])))
    return result
def pairs(rows):
    prev=None
    for r in rows:
        yield r,features(r,prev) if r['tid'] else []
        prev=r
def fit(rows):
    counts=defaultdict(lambda:[0,0]);agg=[0,0]
    for _,opts in pairs(rows):
        for ks,y in opts:
            agg[0]+=1;agg[1]+=y
            for key in ks:counts[key][0]+=1;counts[key][1]+=y
    return counts,(agg[1]+1)/(agg[0]+2)
def test(rows,tables):
    counts,avg=tables;result=[]
    for r,opts in pairs(rows):
        b=bool(r['base']);out=dict(did=r['did'],tid=r['tid'],base=b,emission=b,private=b,peer=b)
        if r['bi']==0 and opts:
            probs=[]
            for ks,y in opts:
                last=avg;ps=[]
                for key in ks:
                    n,s=counts.get(key,(0,0));last=(16*last+s)/(16+n);ps.append(last)
                probs.append(ps)
            for i,a in enumerate(('emission','private','peer')):
                if probs[1][i]>probs[0][i]+.10:out[a]=opts[1][1];out[a+'_switch']=True
        result.append(out)
    return result
def main():
    cache={}
    for pat in ('e396*/history/work_cache.pkl','e473*/evaluation_q4b/work_cache.pkl'):
        x=pickle.load(open(next(X.glob(pat)),'rb'));cache.update({k[1]:v['value'] for k,v in x.items() if k[0]=='execute' and not v['error']})
    for ds in ('sparc','cosql'):
        tr=read(next(X.glob(f'e498*/features_train_{ds}.json')));dbs=sorted({r['db'] for r in tr});cv=[]
        for j in range(5):
            val=set(dbs[j::5]);cv+=test([r for r in tr if r['db'] in val],fit([r for r in tr if r['db'] not in val]))
        out={'train_oof':cv};tables=fit(tr)
        pools=read(HERE/f'pools_{ds}.json');refs=read(next(X.glob(f'e429*/paired_{ds}.json')));small=read(next(X.glob(f'e473*/q4b_paired_{ds}.json')));allr=read(HERE/f'replay_{ds}.json')
        for a in ('independent','q4b'):
            rows=[]
            for r,p,s,ref in zip([v for v in allr if v['mode']==a],pools,small,refs):
                anchor=(s if a=='q4b' else ref)['arms'][a];db=r['db'];ss=p[a]
                prev=cache.get((anchor['sql'],db));bi=-1;gs=[]
                for j,g in enumerate(r['groups']):
                    info=cache.get((ss[g[0]],db))
                    if (prev and info and prev['sig']==info['sig']) or any(ss[k]==anchor['sql'] for k in g):bi=j
                    gs.append(dict(slots=g,empty=not (info and info['n'])))
                rows.append(dict(did=r['did'],tid=r['tid'],g=gs,base=anchor['final']['ts'],flags=r['flags'],bi=bi))
            out[a]=test(rows,tables)
        save(HERE/f'transition_{ds}.json',out)
if __name__=='__main__':main()
