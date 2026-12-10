from functools import lru_cache
from collections import Counter
from pathlib import Path
import json,pickle,sys
from sqlglot import parse_one,exp,errors
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e467_adaptive_candidates'))
from adaptive import frozen,V,submit,read
@lru_cache(25000)
def canonical(sql):
    if not sql:return None
    try:q=parse_one(sql,read='sqlite')
    except errors.SqlglotError:return None
    if not isinstance(q,exp.Query):return None
    return q.sql(dialect='sqlite',normalize=True)
def main():
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    systems=frozen.load_frozen()
    for ds in ('sparc','cosql'):
        mod=systems[ds]['S'];rows=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        sources={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        checked=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
        out=[];last={}
        for r,v in zip(rows,checked):
            j=r['tid'];db=r['db'];did=r['did'];cs={}
            assert (did,j)==(v['did'],v['tid'])
            def get(k):
                raw=sources[did]['turns'][j]['arms']['independent']['chains'][k]['pred_sql']
                pkt=cache[ds,raw,r['gold'],db]['value'];s=pkt['sql'];assert v['sqls'][k]==s
                for x,ans in pkt['executions'].items():mod._E[db,x]=ans
                cs[k]=dict(slot=k,raw=raw,sql=s,r4=pkt['r4'])
                result=mod.exq(s,db) if s else None
                return result['sig'] if result is not None else None
            six=(0,1,2,4,5,6)
            sig={k:get(k) for k in six};q=canonical(cs[0]['sql']);winner=sig[0]
            votes=Counter(x for x in sig.values() if x is not None)
            skip=(q is not None and q==canonical(cs[4]['sql']) and winner is not None and winner==sig[4]
                  and any(sig[k]==winner for k in (1,2,5,6)) and votes[winner]>1+max((n for k,n in votes.items() if k!=winner),default=0))
            calls=6
            if not skip:
                calls+=j-last.get(did,-1);last[did]=j;get(3)
            r['cands']=[cs[k] for k in sorted(cs)]
            out.append(dict(did=did,tid=j,db=db,visible=len(cs),requests=calls,arms={'adaptive':dict(covered=any(v['flags'][k] for k in cs))}))
        assert sum(r['requests'] for r in out)==6*len(rows)+sum(j+1 for j in last.values())
        mod.set_ctx(rows);sel=V.C.Selector(mod)
        for i,(r,o) in enumerate(zip(rows,out)):
            if not r['tid']:state=None
            sel.index=i;c=sel.choose(r);db=r['db']
            s,state,_=submit(r['q'],c['sql'],H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
            o['arms']['adaptive']['sql']=s
        (H/f'policy_train_{ds}.json').write_text(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
