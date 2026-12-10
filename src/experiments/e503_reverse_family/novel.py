"""Can a new result endorsed by two external P1 chains reach the submission?"""
import sys
from collections import Counter,defaultdict
from family import HERE,json,read,setup,sig,generated_signature,summarize
from build import perturbed

def run(ds):
    rows=setup(ds);r1=read(HERE/f'r1_{ds}.json')
    outcomes=[];count=defaultdict(Counter);events=[]
    pairs=[('llama','deepseek'),('r1','deepseek'),('llama','r1')]
    for r,z in zip(rows,r1):
        db=r['db'];donors={**r['donors'],'r1':(z['sql'],z['y'])}
        row=dict(did=r['did'],db=db,tid=r['tid'],base=r['y'])
        pool=Counter()
        if r['tid']:
            pool.update(s for sql in r['sql'] if (s:=sig(ds,db,sql)) is not None)
        for a,b in pairs:
            pair=a+'_'+b;row[pair]=row[pair+'_weak']=r['y']
            if not r['tid']:continue
            s,y=donors[a];t,other=donors[b]
            u=generated_signature(ds,db,s)
            if u is None or u in pool or generated_signature(ds,db,t)!=u:continue
            # Use the first named representative and its own TS grade.
            count[pair]['original_match']+=1
            su=perturbed(ds,db,s)
            if su is None or su!=perturbed(ds,db,t):continue
            row[pair]=y
            weak=max(pool.values(),default=0)<=3
            if weak:row[pair+'_weak']=y
            count[pair]['verified']+=1
            count[pair]['previously_blind_and_right']+=bool(not any(r['flags']) and y)
            count[pair]['representatives_disagree_on_ts']+=bool(y!=other)
            events.append(dict(i=r['i'],pair=pair,did=r['did'],db=db,tid=r['tid'],weak=weak,old=r['y'],new=y,blind=not any(r['flags'])))
        outcomes.append(row)
    scores=summarize(outcomes)
    (HERE/f'novel_{ds}.json').write_text(json.dumps(dict(counts=count,scores=scores,events=events),indent=1))
    print(ds,scores)

if __name__=='__main__':run(sys.argv[1])
