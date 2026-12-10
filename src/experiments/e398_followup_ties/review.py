import json
import pickle
import sys
from pathlib import Path
from collections import Counter

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'e397_history_selection'))
from test_policies import SRC, read, choose

def dialogues(ds,cache,em):
    meta={(r['did'],r['tid']):r for r in read(OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
    chosen={(r['did'],r['tid']):r for r in read(SRC/f'selected_{ds}_independent.json')}
    with (SRC/f'dialogs_{ds}.jsonl').open() as fd:
        for d in map(json.loads,fd):
            rows=[]
            for j,t in enumerate(d['turns']):
                key=d['did'],j
                ref=chosen[key]; db=d['db']; gold=meta[key]['gold']
                vals=[cache[ds,c['pred_sql'],gold,db]['value'] for c in t['arms']['independent']['chains']]
                sql=[v['sql'] for v in vals]
                sig=[e['sig'] if e else None for e in [v['executions'].get(v['sql']) for v in vals]]
                lab=[dict(v['labels'][v['sql']]['normal'],em=em[v['sql'],gold,db]['value']) for v in vals]
                k=ref['slot']
                assert sql[k]==ref['sql'] and lab[k]==ref['labels']
                rows.append(dict(ds=ds,did=d['did'],j=j,db=db,q=meta[key]['q'],sql=sql,sig=sig,lab=lab,k=k))
            yield rows

def supporters(sig,k):
    return {i for i,s in enumerate(sig) if s is not None and s==sig[k]}

def load():
    return (pickle.load(open(SRC/'candidate_cache.pkl','rb')),pickle.load(open(SRC/'em_cache.pkl','rb')))

if __name__=='__main__':
    cache,em=load();cases=[]
    for ds in ['sparc','cosql']:
        for rows in dialogues(ds,cache,em):
            prev=set(); last=None
            for r in rows:
                k=r['k'];sig=r['sig'];n=choose(sig,k,prev)
                if n!=k:
                    cases.append(dict(ds=ds,did=r['did'],tid=r['j'],before_q=last['q'],q=r['q'],prev_sql=lastsql,base=r['sql'][k],alt=r['sql'][n],prior=sorted(prev),base_slots=sorted(supporters(sig,k)),alt_slots=sorted(supporters(sig,n)),base_labels=r['lab'][k],alt_labels=r['lab'][n]))
                prev=supporters(sig,n);last=r;lastsql=r['sql'][n]
    (OUT/'cases.json').write_text(json.dumps(cases,indent=2))
    for i,r in enumerate(cases): print(i,r['ds'],r['before_q'],'=>',r['q'])
