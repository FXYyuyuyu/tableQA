"""Exploratory veto only for an isolated anchor opposed by unanimous alternative behavior and clause evidence."""
from experiment import H,E,read,submit,trial,comparison
import json
def main():
    out={}
    for ds in ('sparc','cosql'):
        records=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        active=read(E/'e392_history_factorial'/f'selected_{ds}_independent.json')
        rows={(r['did'],r['tid']):(r,a) for r,a in zip(records,active)}
        preds={(r['did'],r['tid']):r for r in read(E/'e448_cluster_scores'/f'calibration_{ds}.json')}
        panel={(r['did'],r['tid']):r for r in read(E/'e454_explicit_relation'/f'paired_{ds}.json')}
        for src in ('mirror','panel'):
            audits={(r['did'],r['tid']):r for r in read(H/f'audit_{src}_{ds}.json')}
            paired=read(H/f'paired_{src}_{ds}.json')
            events=[]
            for row in paired:
                key=row['did'],row['tid'];db=row['db'];t,a=rows[key]
                cs=preds[key]['sqls'];base=a['slot']
                if src=='panel':
                    baseline=panel[key]['arms']['compiled'];cs=baseline['candidates'];base=baseline['slot']
                k=base
                if key in audits:
                    audit=audits[key];d=audit['diag'];slots=audit['slots']
                    k=slots['old_anchor']-1
                    groups=d['groups'].get('target',[])
                    alt=next((g for g in groups if base not in g),[])
                    if len(groups)==2 and [base] in groups and len(alt)>=3 and len({cs[j] for j in alt})>=2 and slots['clause']-1 in alt and d['score'][str(base)]<max(d['score'].values()):
                        k=slots['combined_anchor']-1
                        events.append(dict(key=key,db=db))
                if not key[1]:state=None
                s,state,_=submit(t['q'],cs[k],H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
                row['labels']['veto']=trial.labels(('train',ds,db,s,t['gold']))[1]
            out[src+':'+ds]=dict(events=events,all=comparison(paired,'veto','old_anchor')['counts'],outside=comparison([r for r in paired if r['db']!='insurance_fnol'],'veto','old_anchor')['counts'])
    (H/'corroboration.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__': main()
