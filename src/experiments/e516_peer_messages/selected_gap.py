"""Signed actual submitted-cluster gap; distinguish rewritten SQL and missing correct answers."""
from collections import Counter
import pickle
from common516 import HERE,X,read,save,subset
from forkscore import result
from functools import lru_cache
result=lru_cache(None)(result)
def gap(ds,db,sqls,flags,indices,chosen):
    by=Counter();yes=set()
    for j in indices:
        g=result(ds,db,sqls[j])
        if g is not None:
            by[g]+=1
            if flags[j]:yes.add(g)
    if not yes:return 'correct_absent'
    s=result(ds,db,chosen)
    if s not in by:return 'submission_outside_pool'
    return str(by[s]-max(by[g] for g in yes))
def main():
    from guard import submit
    tables={}
    for ds in ('sparc','cosql'):
        ks=subset(ds)[0];c=read(next(X.glob(f'e498*/features_dev_{ds}.json')))
        formal=read(next(X.glob(f'e495*/dev_sql_{ds}.json')))
        arch=read(next(X.glob(f'e429*/paired_{ds}.json')))
        p=read(HERE/f'pools_{ds}.json');four=read(HERE/f'final4_{ds}.json')
        chosen=(HERE/'miss_eval'/f'pred_{ds}_full4.sql').read_text().strip().splitlines();chosen=[s for s in chosen if s.strip()]
        assert len(chosen)==len(c)
        counts={};events=[]
        for i,r in enumerate(c):
            db=r['db'];q=p[i]['q'];state=state if r['tid'] else None
            sql,state,_=submit(q,chosen[i],X.parents[1]/'data'/ds/'database'/db/(db+'.sqlite'),state)
            def store(name,v):counts.setdefault(name,Counter())[v]+=1
            if r['miss']:
                for k,ids,s in [('7',range(7),arch[i]['arms']['full']['sql']),('4',ks,sql)]:
                    v=gap(ds,db,formal[i]['sqls'],r['flags'],ids,s);store('miss'+k,v)
            if not r['tid']:continue
            for a,b,k,ids in [('independent','shared','7',range(7)),('ind4','share4','4',ks)]:
                m=arch[i]['arms'] if k=='7' else four[i]
                x,y=[v['final']['ts'] if k=='7' else v['ts'] for v in (m[a],m[b])]
                if x==y:continue
                arm='independent' if y else 'shared'
                v=gap(ds,db,p[i]['independent' if y else 'shared_all'],arch[i]['arms'][arm]['slots'],ids,m[a if y else b]['sql'])
                store(k+('win' if y else 'loss'),v)
        tables[ds]=counts
    save(HERE/'selected_gap.json',tables)
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(next(X.glob('e422_*'))))
    main()
