"""One-turn 6+1 comparison with the same selector in all arms."""
from portfolio import *
from collections import defaultdict
def vote(sigs):
    counts=Counter(s for s in sigs if s is not None)
    return next((k for k,s in enumerate(sigs) if s in counts and counts[s]==max(counts.values())),None)
output={}
for ds in ('sparc','cosql'):
    _,_,pool,_=sources(ds,'dev');fs=read(next(X.glob('e498*/features_dev_'+ds+'.json')))
    focus=read(H/f'result_natural_{ds}_focus.json')['rows']
    strong=read(H/f'result_natural_{ds}_thinking.json')['rows']
    counts=defaultdict(Counter)
    for i,ar in focus.items():
        r=fs[int(i)];base=[signature(ds,r['db'],s) for s in pool[int(i)]['sqls']]
        orig_slot=vote(base);flags=r['flags'];old=bool(orig_slot is not None and flags[orig_slot])
        hist=Counter(s for k,s in enumerate(base) if s is not None and k!=3).most_common()
        tie=len(hist)>=2 and hist[0][1]==hist[1][1]
        for name in ('focus','focus_think_rows'):
            y=(ar if name=='focus' else strong[i])[name]
            for gate in ('always','six_tied'):
                if gate=='six_tied' and not tie:continue
                c=counts[name+'/'+gate];c['calls']+=1;new=base.copy();new[3]=signature(ds,r['db'],y['sql'])
                labels=flags.copy();labels[3]=y['y'];k=vote(new);correct=bool(k is not None and labels[k])
                c['win']+=not old and correct;c['loss']+=old and not correct
                c['gain']+=not any(flags) and any(labels);c['drop']+=any(flags) and not any(labels)
    output[ds]=counts
(H/'six.json').write_text(json.dumps(output,indent=1))
