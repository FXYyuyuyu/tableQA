"""Test previous displayed fields as evidence for retaining an entity identifier."""
from experiment import *
from collections import defaultdict
ARMS=('history','deictic','two_sources','control','omit','omit_bound','omit_word','across','within')
CUE=re.compile(r'\b(their|these|those|them|each|corresponding|named|listed|associated|also|for every)\b',re.I)
def run_history(ds,rows,split):
    out=[];events=[];stats=Counter();seen_db={}
    for r,tr in rows:
        db=r['db'];chosen=r['selected'];parsed=parse(ds,db,chosen)
        if r['tid']==0:prev=None;upstream={}
        result={a:r['base'] for a in ARMS}
        if r['tid'] and parsed and prev:
            body,initial=parsed; old=set(initial);prev_fields=set(prev[1]);qs=r['sqls']
            gs=groups(ds,db,qs);base=signature(ds,db,chosen)
            idx=next((j for j,g in enumerate(gs[:2]) if signature(ds,db,qs[g[0]])==base),None)
            if idx is not None and len(gs)>=2:
                other=gs[1-idx]
                # Last observed gettable display from a different dialogue on this DB.
                placebo=next((s for did,s in reversed(list(seen_db.get(db,{}).items())) if did!=r['did']),set())
                proposals={}
                for k in other:
                    cand=parse(ds,db,qs[k])
                    if not cand or cand[0]!=body:continue
                    new=set(cand[1]);added=new-old
                    if new<old and (old-new)<=prev_fields and new-prev_fields:
                        proposals.setdefault('omit',k)
                        question=r['q'].rsplit('|',1)[-1]
                        if all(named(f,question) for f in new-prev_fields) and not any(named(f,question) for f in old-new):
                            proposals.setdefault('omit_word',k)
                            now=[bindings(tr[j],ds,db) for j in range(len(tr)) if j not in other]
                            if any(new<=b and not (old-new)&b for b in now):
                                proposals.setdefault('omit_bound',k)
                    if not added or not old<new:continue
                    for arm,evidence in [('history',prev_fields),('deictic',prev_fields),('two_sources',prev_fields),('control',placebo)]:
                        if not added<=evidence:continue
                        if arm in ('deictic','two_sources') and not CUE.search(r['q'].rsplit('|',1)[-1]):continue
                        if arm=='two_sources' and not any(added<=fields for j,fields in upstream.items() if j not in other):continue
                        proposals.setdefault(arm,k)
                        if arm=='deictic':
                            identity_tables={f.split('.')[0] for f in added}
                            requested_tables={f.split('.')[0] for f in old}
                            if identity_tables.isdisjoint(requested_tables):proposals.setdefault('across',k)
                            if identity_tables==requested_tables:proposals.setdefault('within',k)
                if proposals:
                    for a,k in proposals.items():
                        result[a]=bool(r['correct'][k]);stats[a]+=1
                    events.append(dict(did=r['did'],tid=r['tid'],db=db,q=r['q'],base=r['base'],before=chosen,previous=prev[1],choices={a:qs[k] for a,k in proposals.items()},result=result))
        out.append(dict(did=r['did'],db=db,base=r['base'],**result))
        prev=parsed
        upstream={j:bindings(t,ds,db) for j,t in enumerate(tr)}
        if parsed:
            bank=seen_db.setdefault(db,{});bank.pop(r['did'],None);bank[r['did']]=set(parsed[1])
    def flip(pairs):return [sum(not x and y for x,y in pairs),sum(x and not y for x,y in pairs)]
    dialogs=defaultdict(list)
    for r in out:dialogs[r['did']].append(r)
    report={a:dict(qm=flip([(r['base'],r[a]) for r in out]),im=flip([(all(r['base'] for r in rr),all(r[a] for r in rr)) for rr in dialogs.values()])) for a in ARMS}
    write(H/f'history_{split}_{ds}.json',dict(arms=report,decisions=stats,events=events))
    print(ds,report,stats)
if __name__=='__main__':run_history(sys.argv[1],inputs(sys.argv[1]),'train')
