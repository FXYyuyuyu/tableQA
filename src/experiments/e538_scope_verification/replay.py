"""Freeze the three-arm decisions without reading candidate correctness."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from scope import bound, evaluate, evidence, key, public

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'e523_compact_roster'
SLOT_NAMES=('P1','P6','P7')

def identity(ds,db,sql):
    return key(bound(ds,db,sql)) or sql

def source_of(ds,db,chosen,slots):
    if not chosen:
        return None,'empty_submission'
    exact=[i for i,s in enumerate(slots) if s==chosen]
    if len(exact)==1:
        return exact[0],'exact'
    if not exact:
        parsed=bound(ds,db,chosen)
        if parsed is not None:
            exact=[i for i,s in enumerate(slots) if key(bound(ds,db,s))==key(parsed)]
            if len(exact)==1:
                return exact[0],'qualified_ast'
    return None,'ambiguous' if exact else 'unmatched'

def decide(ds,db,chosen,slots,notes):
    fallback=dict(sql=chosen,eligible=[],status='no_evidence')
    if not notes:
        return fallback
    support=set()
    excluded=set()
    for note in notes:
        support.update(i for i,v in enumerate(note['checks']) if v=='support')
        excluded.update(i for i,v in enumerate(note['checks']) if v=='exclude')
    if any(note['submitted']=='support' for note in notes) and any(note['submitted']=='exclude' for note in notes):
        return dict(fallback,status='contradictory_submission')
    if support & excluded:
        return dict(fallback,status='contradictory_candidates')
    if not any(note['submitted']=='exclude' for note in notes):
        return dict(fallback,status='submission_not_excluded')
    eligible=sorted(support-excluded)
    remaining={identity(ds,db,s) for i,s in enumerate(slots) if s and i not in excluded}
    choices={identity(ds,db,slots[i]):slots[i] for i in eligible}
    if len(remaining)!=1 or remaining!=choices.keys():
        return dict(fallback,eligible=eligible,status='insufficient_to_choose')
    winner=next(iter(choices.values()))
    return dict(sql=winner,eligible=eligible,status='switched')

def plan(ds):
    src=SOURCE/f'rows_full_{ds}.json'
    # Project the archive to its inference-time fields before constructing evidence.
    rows=[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],
               slots=r['arms']['P167']['slots'],chosen=r['arms']['P167']['chosen'])
          for r in json.loads(src.read_text())]
    past={}
    stats=Counter()
    for r in rows:
        db=r['db']
        history=past.setdefault(r['did'],[])
        own,reason=source_of(ds,db,r['chosen'],r['slots'])
        r['recipient']=own
        r['provenance']=reason
        notes=[]
        if history:
            for slot in range(len(r['slots'])):
                note=evidence(ds,db,history,slot,r['q'])
                if note is not None:
                    checks=[evaluate(ds,db,s,note) for s in r['slots']]
                    submitted=evaluate(ds,db,r['chosen'],note)
                    notes.append(dict(public(note),checks=checks,submitted=submitted,
                                      current_turn=r['tid'],sender_name=SLOT_NAMES[slot]))
            stats['followups']+=1
            stats['source_'+reason]+=1
            stats['rows_with_any_scope']+=bool(notes)
        r['evidence']=notes
        r['B']=decide(ds,db,r['chosen'],r['slots'],[n for n in notes if n['source']==own] if own is not None else [])
        r['C']=decide(ds,db,r['chosen'],r['slots'],notes if own is not None else [])
        if notes:
            stats['recipient_bound_with_scope']+=own is not None
            stats['B_'+r['B']['status']]+=1
            stats['C_'+r['C']['status']]+=1
        history.append(r)
    filename=HERE/f'plan_{ds}.json'
    filename.write_text(json.dumps(dict(stats=stats,rows=rows),ensure_ascii=False,indent=1))
    digest=hashlib.sha256(filename.read_bytes()).hexdigest()
    (HERE/f'plan_{ds}.sha256').write_text(digest+'\n')
    print(ds,stats,'sha256',digest,flush=True)

if __name__=='__main__':
    plan(sys.argv[1])
