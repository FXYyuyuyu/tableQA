"""Replay one verified-or-unverified challenger into a duplicated active slot."""
import json, math
from collections import Counter
from pathlib import Path
from natural514 import HERE,read,sig,winner,summarize

def entropy(groups):
    counts=Counter(groups)
    return -sum((n/len(groups))*math.log(n/len(groups)) for n in counts.values())

def reserve(sqls,groups,child,child_group):
    if child in sqls or child_group is None:
        return None
    prior=entropy(groups)
    choices=[]
    for j,sql in enumerate(sqls):
        if sqls.count(sql)<2:
            continue
        g=list(groups);g[j]=child_group
        after=entropy(g)
        if after+1e-12>=prior:
            choices.append((round(after,12),j))
    return max(choices)[1] if choices else None

def run(ds):
    rows=[];counts=Counter();events=[]
    for eid in ('511','512'):
        folder=next(HERE.parent.glob('e'+eid+'_*'))
        receiver={r['did']:r['pair'][0] for r in read(folder/f'plan_{ds}.json')}
        for r in read(folder/f'paired_{ds}.json'):
            db=r['db'];tid=r['tid'];ss=r['arms']['control']['slots'];flags=r['coverage']['control']
            gg=[sig(ds,db,x) for x in ss];w=winner(gg);base=bool(w is not None and flags[w]);y=base
            k=receiver[r['did']];alt=r['arms']['reverse']['slots'][k];ay=r['coverage']['reverse'][k]
            j=reserve(ss,gg,alt,sig(ds,db,alt)) if tid else None
            if j is not None:
                new=ss.copy();g=gg.copy();ys=list(flags);new[j]=alt;g[j]=sig(ds,db,alt);ys[j]=ay
                assert set(ss)<=set(new) and entropy(g)+1e-12>=entropy(gg) and (not any(flags) or any(ys))
                counts['admissions']+=1
                counts['entropy_up']+=entropy(g)>entropy(gg)+1e-12
                counts['coverage_gain']+=any(ys) and not any(flags)
                counts['slot_gain']+=ay and not flags[j]
                counts['slot_loss']+=flags[j] and not ay
                w=winner(g);y=bool(w is not None and ys[w])
                if y!=base:events.append(dict(db=db,did=r['did'],tid=tid,won=y))
            rows.append(dict(db=db,did=r['did'],tid=tid,base=base,reserve=y))
    return dict(dialogues=len({r['did'] for r in rows}),turns=len(rows),metrics=counts,changes=summarize(rows),events=events)

if __name__=='__main__':
    results={ds:run(ds) for ds in ('sparc','cosql')}
    (HERE/'reserve.json').write_text(json.dumps(results,indent=1))
