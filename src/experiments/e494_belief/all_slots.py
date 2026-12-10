"""Cluster votes plus bounded mean compatibility of every member with previous evidence."""
from belief import *
from experiment import parse
from common479 import execute
@lru_cache(4000)
def columns(ds,db,sql):
    parsed=parse(ds,db,sql)
    if not parsed:return {}
    sig=signature(ds,db,sql)
    if not sig or not sig[1]:return {}
    return {key:frozenset(r[j] for r in sig[1] if r[j]!='None') for j,key in enumerate(parsed[1])}
@lru_cache(16000)
def evidence(ds,db,a,b,op):
    match=compatible(ds,db,a,b,op)
    if match is not None:return 2*match-1
    if op=='count':return 0
    lhs=columns(ds,db,a);rhs=columns(ds,db,b)
    vals=[]
    for k in lhs.keys() & rhs.keys():
        if not lhs[k] or not rhs[k]:continue
        ok=(rhs[k]==lhs[k]) if op=='same' else (rhs[k]<=lhs[k]) if op=='subset' else rhs[k].isdisjoint(lhs[k])
        vals.append(1 if ok else -1)
    return sum(vals)/len(vals) if vals else 0
@lru_cache(4000)
def clues(ds,db,sql):
    # Only observed strings. Ignore numbers, common booleans and very short values.
    _,sig,_=execute(ds,db,sql)
    if not sig or len(sig[1])>500:return set()
    import ast as literal
    out=set()
    for row in sig[1]:
        for x in row:
            try:v=literal.literal_eval(x)
            except (ValueError,SyntaxError):continue
            if isinstance(v,str) and 3<=len(v.strip())<=50 and re.search('[a-z]',v,re.I):
                term=v.lower().strip()
                if term not in ('yes','true','false','none','unknown','all','the'):out.add(term)
    return out
def anchor_match(ds,db,prev,q):
    if len(prev)<2:return [False]*len(prev)
    facts=[clues(ds,db,sql) for sql,_,_ in prev]
    return [any(re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',q,re.I) for t in current-facts[1-i]) for i,current in enumerate(facts)]
def run_all(ds,split):
    out=[];events=[];stats=Counter()
    for r,_ in (inputs(ds) if split=='train' else dev_rows(ds)):
        db=r['db'];qs=r['sqls'];gs=groups(ds,db,qs)
        if not r['tid']:prev=[]
        op=operation(r['q'])
        labels={a:r['base'] for a in ('one','both','uniform','ancestry','no_history','mentioned','oracle_anchor')}
        if prev and op and len(gs)>=2:
            stats['evaluated_turns']+=1
            per=[[evidence(ds,db,a,sql,op) for a,_,_ in prev] for sql in qs]
            sig=signature(ds,db,r['selected'])
            ix=next((j for j,g in enumerate(gs) if signature(ds,db,qs[g[0]])==sig),None)
            special=len(prev)>1 and not prev[0][2] and prev[1][2]
            if ix is not None:
                changes={};seen=False
                hit=anchor_match(ds,db,prev,r['q'].rsplit('|',1)[-1])
                if any(hit):stats['anchor_mentioned']+=1
                if hit==[False,True]:stats['only_runner_mentioned']+=1
                for arm in labels:
                    terms=prev[:1] if arm=='one' else prev
                    weights=[1 if arm=='uniform' else len(g) for a,g,v in terms]
                    if arm=='mentioned' and sum(hit)==1:weights=[int(x) for x in hit]
                    # Offline diagnostic only: supply the previous representative's TS.
                    if arm=='oracle_anchor' and any(t[2] for t in terms):weights=[int(t[2]) for t in terms]
                    def adjustment(k):
                        if arm=='no_history':return 0
                        if arm=='ancestry':return sum(w*(k in g) for w,(_,g,_) in zip(weights,terms))/sum(weights)
                        return sum(w*x for w,x in zip(weights,per[k]))/sum(weights)
                    avg=[sum(adjustment(k) for k in g)/len(g) for g in gs]
                    if arm=='both' and max(avg)-min(avg)>1e-8:
                        seen=True;stats['differentiated']+=1;stats['special_differentiated']+=int(special)
                    # Preserve frozen decision until the extra evidence beats its vote margin.
                    margins=[avg[j]-avg[ix]-max(0,len(gs[ix])-len(g)) for j,g in enumerate(gs)]
                    j=max(range(len(gs)),key=lambda i:margins[i])
                    if j!=ix and margins[j]>1e-8:
                        g=gs[j];k=max(g,key=adjustment)
                        labels[arm]=r['correct'][k];changes[arm]=k
                if changes or seen:events.append(dict(did=r['did'],tid=r['tid'],db=db,special=special,base=r['base'],labels=labels,picks=changes))
        out.append(dict(did=r['did'],base=r['base'],**labels))
        prev=[(qs[g[0]],g,r['correct'][g[0]]) for g in gs[:2]]
    scores={a:paired(out,'base',a) for a in labels}
    scores['both_vs_one']=paired(out,'one','both')
    scores['mention_vs_both']=paired(out,'both','mentioned')
    scores['oracle_vs_both']=paired(out,'both','oracle_anchor')
    write(H/f'all_{split}_{ds}.json',dict(stats=stats,scores=scores,events=events))
if __name__=='__main__':run_all(*sys.argv[1:3])
