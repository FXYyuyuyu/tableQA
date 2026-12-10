"""Same-slot exchanges, cross-family support and matched one-slot information transfer."""
from collections import Counter,defaultdict
import sys
from family import FAMILIES,HERE,calls,generated_signature,json,read,setup,sig,summarize,vote

def anchored_majority(cands):
    counts=Counter(s for s,y in cands if s is not None)
    if not counts:return False
    high=max(counts.values())
    return next(bool(y) for s,y in cands if s is not None and counts[s]==high)

def replay(ds):
    rows=setup(ds)
    r1=read(HERE/f'r1_{ds}.json')
    assert len(r1)==len(rows)
    old=read(HERE/f'family_{ds}.json')
    panel={v['i']:v['options'] for v in old['receiver']}
    _,new=calls(ds,rows,[x['sql'] for x in r1])
    assert set(new)==set(panel)
    for i,v in new.items():panel[i].update(v)
    models=(*FAMILIES,'r1')
    events=[];matched=defaultdict(list);counts=defaultdict(Counter);extra=[];fixed=[];receivers=[];tst=defaultdict(list)
    for r,v in zip(rows,r1):
        db=r['db'];i=r['i'];loc={k:r[k] for k in ('db','did','tid')}
        assert all(v[k]==r[k] for k in loc)
        r['donors']['r1']=(v['sql'],v['y'])
        qpool=[(sig(ds,db,s),f) for s,f in zip(r['sql'],r['flags'])]
        orig=anchored_majority(qpool); base=r['y']
        rr=dict(**loc,base=base); fr=dict(**loc,base=orig); ar=dict(**loc,base=base)
        for a in models:
            sql,y=r['donors'][a];foreign=generated_signature(ds,db,sql)
            fr[a]=anchored_majority([(foreign,y),*qpool[1:]]) if r['tid'] else orig
            rr[a]=vote(ds,r,[(sql,y)]) if r['tid'] else base
            if r['tid']:
                c=counts[a];c['n']+=1;c['blind']+=not any(r['flags']);c['new']+=bool(y and not any(r['flags']))
                c['lost']+=bool(not y and r['flags'][0] and not any(r['flags'][1:]))
                c['single_ts']+=bool(y)
                if y and not any(r['flags']):events.append(dict(**loc,family=a,category='new coverage'))
        for a,b in [('llama','deepseek'),('llama','r1')]:
            add=[r['donors'][x] for x in (a,b)]
            name=a+'_'+b
            rr[name]=vote(ds,r,add) if r['tid'] else base
            rr[name+'_confirm']=vote(ds,r,add,True) if r['tid'] else base
            if r['tid']:counts[name]['new']+=bool(not any(r['flags']) and any(y for s,y in add))
        for a in ('control','qwen',*models):
            value=panel[i][a] if i in panel else None
            ar[a]=vote(ds,r,[value]) if value else base
        if i in panel:
            for a in models:
                for ref in ('qwen','control'):
                    x=panel[i][a][1];y=panel[i][ref][1]
                    matched[a+' vs '+ref].append((bool(y),bool(x)))
                ref='control'
                # One native foreign P1, five unchanged Qwen P2/P3/P5/P6/P7 and one matched receiver at P4.
                foreign=(generated_signature(ds,db,r['donors'][a][0]),r['donors'][a][1])
                raw=[foreign,*qpool[1:]]
                def choose(arm):
                    sq,y=panel[i][arm];c=raw.copy();c[3]=(generated_signature(ds,db,sq),y)
                    return anchored_majority(c)
                tst[a].append(dict(**loc,base=choose(ref),shared=choose(a)))
            for a,(sq,y) in panel[i].items():
                counts['recv_'+a]['correct']+=bool(y)
                counts['recv_'+a]['new']+=bool(y and not any(r['flags']))
        extra.append(rr);fixed.append(fr);receivers.append(ar)
    def pair(rows0,own,others):
        return summarize([{**{k:r[k] for k in ('db','did','tid')},'base':r[own],**{a:r[a] for a in others}} for r in rows0])
    comps={k:[sum(b and not a for a,b in l),sum(a and not b for a,b in l)] for k,l in matched.items()}
    equal={}
    for a,changed in tst.items():
        ix={(r['did'],r['tid']):r for r in changed}
        # For non-panel turns use the same six-Qwen-plus-foreign-P1 portfolio with native P4 in both arms.
        full=[]
        for r in fixed:
            full.append(ix.get((r['did'],r['tid']),dict(db=r['db'],did=r['did'],tid=r['tid'],base=r[a],shared=r[a])))
        equal[a]=summarize(full)['shared']
    result=dict(counts=counts,extra=summarize(extra),swap=summarize(fixed),receiver=summarize(receivers),
                receiver_vs_control=pair(receivers,'control',models),receiver_vs_qwen=pair(receivers,'qwen',models),
                current_seven=equal,slot=comps,panel=len(panel),eligible=old['eligible'],events=events,rows=panel)
    (HERE/f'hybrid_{ds}.json').write_text(json.dumps(result,indent=1))
    print(ds,{k:result[k] for k in ('extra','swap','receiver_vs_control','current_seven')},flush=True)

if __name__=='__main__':replay(sys.argv[1])
