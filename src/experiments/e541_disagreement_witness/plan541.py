"""Build matched fixed-pool adjudication plans before recording TS labels."""
import hashlib
import json
from collections import Counter
import sys

from checks import HERE,EXPS,contrasts,text_proof,history_proof,execute,bound,key
sys.path.insert(0,str(EXPS/'e538_scope_verification'))
from replay import source_of

def read(path):
    return json.loads(path.read_text())

def node_id(ds,db,sql):
    return key(bound(ds,db,sql)) or sql

def same_claim(note):
    return note['question_id'],note['pass_slot'],note['fail_slot']

def decision(ds,row,notes):
    slots,db=row['slots'],row['db']
    fallback=dict(sql=row['chosen'],status='no_witness',eligible=[])
    if not notes:
        return fallback
    claims={same_claim(note) for note in notes}
    if any((t,b,a) in claims for t,a,b in claims):
        return dict(fallback,status='conflict_on_same_disagreement')
    eliminated={node_id(ds,db,slots[b]) for _,_,b in claims}
    valid={node_id(ds,db,s):s for s in slots if s and execute(ds,db,s)[0]!='error'}
    original=node_id(ds,db,row['chosen'])
    if original not in eliminated:
        return dict(fallback,status='original_not_refuted')
    remaining={k:s for k,s in valid.items() if k not in eliminated}
    supported={node_id(ds,db,slots[a]) for _,a,_ in claims}
    eligible=[i for i,s in enumerate(slots) if s and node_id(ds,db,s) in supported & remaining.keys()]
    if len(remaining)!=1 or not eligible:
        return dict(fallback,status='alternative_not_unique',eligible=eligible)
    return dict(sql=next(iter(remaining.values())),status='switched',eligible=eligible,
                witnessed_pairs=[list(k) for k in sorted(claims)])

def run(ds):
    archive=read(EXPS/f'e523_compact_roster/rows_full_{ds}.json')
    rows=[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],chosen=r['arms']['P167']['chosen'],
               slots=r['arms']['P167']['slots']) for r in archive]
    past={}
    counts=Counter()
    for r in rows:
        db,slots=r['db'],r['slots']
        before=past.setdefault(r['did'],[])
        issues=contrasts(ds,db,slots)
        notes=[]
        source,reason=source_of(ds,db,r['chosen'],slots)
        for k,c in enumerate(issues):
            note=text_proof(c,r['q'],before,r['tid'])
            if note:
                notes.append(dict(note,source='text',question_id=k))
            if before:
                for i in range(len(slots)):
                    proof=history_proof(ds,db,c,r,before,i,slots)
                    if proof:
                        notes.append(dict(proof,question_id=k))
        text=[n for n in notes if n['source']=='text']
        own=[n for n in notes if n['source']==source] if source is not None else []
        peer=[n for n in notes if n['source'] not in ('text',source)] if source is not None else []
        known={same_claim(n) for n in [*text,*own]}
        novel=[]
        for n in peer:
            claim=same_claim(n)
            if claim not in known:
                novel.append(n)
                known.add(claim)
        r['contrasts']=issues
        r['notes']=notes
        r['recipient']=source
        r['provenance']=reason
        r['peer_novel']=novel
        r['Q']=decision(ds,r,text)
        r['B']=decision(ds,r,[*text,*own])
        r['C']=decision(ds,r,[*text,*own,*novel])
        counts['issue_turns']+=bool(issues)
        counts['has_text_evidence']+=bool(text)
        counts['has_own_history_evidence']+=bool(own)
        counts['has_novel_peer_evidence']+=bool(novel)
        for k in {c['kind'] for c in issues}:
            counts[k+'_turns']+=1
        for name in ('Q','B','C'):
            counts[name+'_'+r[name]['status']]+=1
        before.append(r)
    path=HERE/f'plan_{ds}.json'
    path.write_text(json.dumps(dict(counts=counts,rows=rows),ensure_ascii=False,indent=1))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE/f'plan_{ds}.sha256').write_text(digest+'\n')
    print(ds,counts,digest,flush=True)

if __name__=='__main__':
    run(sys.argv[1])
