from pathlib import Path
from collections import Counter
import pickle,json,sys
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e392_history_factorial'))
from evaluate_full import E as frozen,V
sys.path.insert(0,str(E/'e422_observed_exclusion'))
from guard import submit
CORE=(1,2,4,5,6)
RESERVE=(0,3)
def read(p):return json.loads(p.read_text())
def lead(votes):
    top=sorted(votes.values(),reverse=True)+[0,0]
    return top[0]-top[1]

def main():
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    systems=frozen.load_frozen()
    for ds in ('sparc','cosql'):
        mod=systems[ds]['S']
        rows=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        archive={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        calibrated=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
        ledger={};outputs=[]
        for r,v in zip(rows,calibrated):
            did,j,db=r['did'],r['tid'],r['db'];assert (did,j)==(v['did'],v['tid'])
            cs=[];votes=Counter();requests=0
            def fetch(k):
                nonlocal requests
                last=ledger.get((did,k),-1)
                assert last<j
                requests+=j-last
                ledger[did,k]=j
                tr=archive[did]['turns'][j]['arms']['independent']['chains'][k]
                raw=tr['pred_sql'];p=cache[ds,raw,r['gold'],db]['value']
                assert p['sql']==v['sqls'][k]
                for s,x in p['executions'].items():mod._E[db,s]=x
                sig=mod.exq(p['sql'],db) if p['sql'] else None
                if sig is not None:votes[sig['sig']]+=1
                cs.append(dict(slot=k,sql=p['sql'],raw=raw,r4=p['r4']))
            for k in CORE:fetch(k)
            for pos,k in enumerate(RESERVE):
                if lead(votes)>len(RESERVE)-pos:break
                fetch(k)
            r['cands']=sorted(cs,key=lambda c:c['slot'])
            outputs.append(dict(did=did,tid=j,db=db,visible=len(cs),requests=requests,arms={'adaptive':dict(covered=any(v['flags'][c['slot']] for c in cs))}))
        assert sum(o['requests'] for o in outputs)==sum(j+1 for j in ledger.values())
        mod.set_ctx(rows);selector=V.C.Selector(mod)
        for i,(o,r) in enumerate(zip(outputs,rows)):
            if r['tid']==0:state=None
            selector.index=i;c=selector.choose(r);db=r['db']
            sql,state,_=submit(r['q'],c['sql'],H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
            o['arms']['adaptive'].update(sql=sql)
        (H/f'policy_train_{ds}.json').write_text(json.dumps(outputs,ensure_ascii=False))
        print(ds,Counter(o['visible'] for o in outputs),sum(o['requests'] for o in outputs),flush=True)
if __name__=='__main__':main()
