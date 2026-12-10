"""Check when a repaired donor can first diverge from the archived, raw gated trajectory."""
from collections import Counter
import json,pickle
from census import H,E,ROOT,read,write,proposals
def main():
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes());repair={}
    for (ds,s,g,db),p in cache.items():
        if not p['error']:assert repair.setdefault((ds,s,db),p['value']['sql'])==p['value']['sql']
    for ds in ('sparc','cosql'):
        totals=Counter();cases=[];mismatch=[]
        for d in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
            db=d['db'];affected=False;uncertain=False;totals['dialogs']+=1
            for j,t in enumerate(d['turns'][:-1]):
                a=t['arms']['gated_sql_prev'];s=[v['pred_sql'] for v in a['chains']];fixed=[repair[ds,q,db] for q in s]
                raw,b,_,_=proposals(ds,db,s);group,_,_,_=proposals(ds,db,fixed)
                after=[fixed[group[0]] if len(group)>=4 and k not in group else v for k,v in enumerate(s)]
                receiving=[k for k in range(7) if len(raw)>=4 and k not in raw]
                actual=[k for k,v in enumerate(d['turns'][j+1]['arms']['gated_sql_prev']['chains']) if v['history_intervened']]
                agrees=(len(raw)==a['votes'] and (raw[0] if raw else None)==a['winner'] and receiving==actual)
                if not agrees:uncertain=True;mismatch.append((d['did'],j))
                changed=[k for k in range(7) if b[k]!=after[k]]
                totals['transitions']+=1;totals['different_transitions']+=bool(changed);totals['different_slot_targets']+=len(changed)
                if changed and not affected:
                    cases.append(dict(did=d['did'],db=db,j=j,slots=changed,raw_group=raw,fixed_group=group,before=[b[k] for k in changed],after=[after[k] for k in changed],decoder_matches=agrees))
                    affected=True
            totals['dialogs_with_difference']+=affected
            totals['dialogs_with_raw_trace_mismatch']+=uncertain
            totals['possibly_affected_including_mismatch']+=affected or uncertain
        write(H/f'exposure_{ds}.json',dict(counts=totals,cases=cases,mismatches=mismatch))
        print(ds,totals,flush=True)
if __name__=='__main__':main()
