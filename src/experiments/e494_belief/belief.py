"""Frozen seven-chain outputs with a bounded two-hypothesis tiebreak."""
import json,re,sys
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
H=Path(__file__).resolve().parent
X=H.parent
sys.path.insert(0,str(next(X.glob('e493_*'))))
from confirm import dev_rows,inputs
from common479 import groups,signature,RESET
sys.path.insert(0,str(next(X.glob('e492_*'))))
from priors import entity,ast,exp
from report492 import paired
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=1))
def operation(q):
    q=q.rsplit('|',1)[-1].lower()
    if re.search(r'\b(except|excluding|other than|not among)\b',q):return 'disjoint'
    if RESET.search(q) or not re.search(r'\b(these|those|them|their|each of|same|this|that|its|previous|above)\b',q):return
    if re.search(r'\b(how many|number of|count)\b',q):return 'count'
    if re.search(r'\b(which|among|with|whose|where|only|over|under|more|less|before|after)\b',q):return 'subset'
    return 'same'
def numeric_count(sql):
    n=ast(sql)
    return isinstance(n,exp.Select) and not n.args.get('group') and len(n.expressions)==1 and isinstance(n.expressions[0].unalias(),exp.Count)
@lru_cache(8000)
def compatible(ds,db,prior,sql,op):
    if op=='count':
        if not numeric_count(sql):return None
        a=signature(ds,db,prior);b=signature(ds,db,sql)
        if not a or not a[1] or not b or len(b[1])!=1 or len(b[1][0])!=1:return None
        return int(str(len(a[1]))==b[1][0][0])
    a,b=entity(ds,db,prior),entity(ds,db,sql)
    if not a or not b or a[0]!=b[0] or a[3] or b[3]:return None
    if op=='disjoint':return int(a[1].isdisjoint(b[1]))
    if op=='subset':return int(b[1]<=a[1])
    return int(a[1]==b[1])
def run(ds,split):
    rows=[];events=[];stats=Counter();prev=[]
    for r,_ in (inputs(ds) if split=='train' else dev_rows(ds)):
        sql=r['sqls'];db=r['db'];gs=groups(ds,db,sql)
        if not r['tid']:prev=[]
        op=operation(r['q'])
        special=len(prev)>1 and not prev[0][2] and prev[1][2]
        weak=len(gs)>=2 and len(gs[0])-len(gs[1])<=1
        labels={m:r['base'] for m in ('one','both','uniform','second')}
        if r['tid']:
            stats['follow']+=1;stats['runner_correct_lead_wrong']+=int(special)
            stats['special_covered_wrong']+=int(special and not r['base'] and any(r['correct']))
        if prev and weak and op:
            bs=signature(ds,db,r['selected'])
            idx=next((i for i,g in enumerate(gs[:2]) if signature(ds,db,sql[g[0]])==bs),None)
            if idx is not None:
                stats['gate']+=1;stats['gate_special']+=int(special)
                alt=gs[1-idx];k=alt[0]
                stats['gate_rescuable']+=int(not r['base'] and r['correct'][k])
                ev=[]
                for anchor,n,_ in prev:
                    a=compatible(ds,db,anchor,r['selected'],op);b=compatible(ds,db,anchor,sql[k],op)
                    ev.append((n,b-a if a is not None and b is not None else 0,a,b))
                informative=any(e[1] for e in ev);stats['informative']+=int(informative)
                stats['informative_special']+=int(special and informative)
                picks={}
                for mode in labels:
                    terms=ev[:1] if mode=='one' else ev[1:] if mode=='second' else ev
                    w=[1 if mode=='uniform' else e[0] for e in terms]
                    delta=sum(x*e[1] for x,e in zip(w,terms))/max(1,sum(w))
                    # No evidence leaves the deployed selector's output untouched.
                    threshold=max(0,len(gs[idx])-len(alt))
                    if 2*delta>threshold:
                        labels[mode]=r['correct'][k];picks[mode]=k
                if informative or special:events.append(dict(did=r['did'],tid=r['tid'],db=db,q=r['q'],op=op,previous_special=special,evidence=ev,picks=picks,base=r['base'],labels=labels))
        rows.append(dict(did=r['did'],base=r['base'],**labels))
        prev=[(sql[g[0]],len(g),bool(r['correct'][g[0]])) for g in gs[:2]]
    scores={m:paired(rows,'base',m) for m in labels}
    scores['both_vs_one']=paired(rows,'one','both')
    write(H/f'belief_{split}_{ds}.json',dict(stats=stats,scores=scores,events=events))
    print(stats,scores)
if __name__=='__main__':run(*sys.argv[1:3])
