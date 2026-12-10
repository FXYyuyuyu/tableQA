"""Replay retained chains, preserving original slot numbers and each arm's submission history."""
from pathlib import Path
import json,pickle,sys
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e392_history_factorial'))
from evaluate_full import E as frozen,V
sys.path.insert(0,str(E/'e422_observed_exclusion'))
from guard import submit
ARMS={'full':[1,2,3,4,5,6,7],'six':[1,2,3,5,6,7],'five_fixed':[2,3,5,6,7],
      'five_lexical':[1,2,3,6,7],'five_semantic':[2,3,4,6,7],'five_marginal':[1,3,5,6,7]}
def read(p):return json.loads(p.read_text())
def main():
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    systems=frozen.load_frozen()
    for ds in ('sparc','cosql'):
        mod=systems[ds]['S'];rows=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        archive={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        canonical=read(E/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        verified=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
        for r,ref in zip(rows,verified):
            r['all']=[]
            for i,tr in enumerate(archive[r['did']]['turns'][r['tid']]['arms']['independent']['chains']):
                raw=tr['pred_sql'];v=cache[ds,raw,r['gold'],r['db']]['value']
                assert ref['sqls'][i]==v['sql'] and (ref['did'],ref['tid'])==(r['did'],r['tid'])
                for s,ex in v['executions'].items():mod._E[r['db'],s]=ex
                r['all'].append(dict(slot=i,raw=raw,sql=v['sql'],r4=v['r4']))
        output=[dict(did=r['did'],tid=r['tid'],db=r['db'],arms={}) for r in rows]
        for arm,ids in ARMS.items():
            table=[dict(r,cands=[r['all'][k-1] for k in ids]) for r in rows]
            mod.set_ctx(table);selector=V.C.Selector(mod)
            for i,(t,o,v) in enumerate(zip(table,output,verified)):
                if t['tid']==0:state=None
                selector.index=i;chosen=selector.choose(t)
                db=t['db'];sql,state,_=submit(t['q'],chosen['sql'],H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
                if arm=='full':assert sql==canonical[i]['sql']
                o['arms'][arm]=dict(sql=sql,covered=any(v['flags'][k-1] for k in ids))
            print(ds,arm,flush=True)
        (H/f'families_train_{ds}.json').write_text(json.dumps(output,ensure_ascii=False))
if __name__=='__main__':main()
