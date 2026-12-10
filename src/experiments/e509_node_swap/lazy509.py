"""Exact prefix certificates with on-demand private-history catch-up."""
import json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=next(HERE.parent.glob('e498_*'))

def decide(seq):
    counts=Counter();first={}
    for k,g in enumerate(seq):
        if g is not None:
            counts[g]+=1;first.setdefault(g,k)
        remaining=len(seq)-k-1
        if counts:
            w=min(counts,key=lambda v:(-counts[v],first[v]))
            if counts[w]>=remaining and all(counts[w]>counts[v]+remaining or
                    (counts[w]==counts[v]+remaining and first[w]<first[v]) for v in counts if v!=w):
                return k+1,first[w]
    return len(seq),None

def replay(ds,split,waves=False):
    rows=json.loads((BASE/f'features_{split}_{ds}.json').read_text())
    direct=catchup=early=burst=0
    for r in rows:
        if not r['tid']:done=[-1]*7
        seq=[None]*7
        for g,c in enumerate(r['g']):
            for k in c['slots']:seq[k]=g
        t=r['tid']; n,w=decide(seq)
        assert w==(r['g'][0]['slots'][0] if r['g'] else None)
        if waves:n=4 if n<=4 else 7
        direct+=n;early+=n<7;debt=sum(t-done[k]-1 for k in range(n));catchup+=debt;burst=max(burst,n+debt)
        for k in range(n):done[k]=t
    return dict(turns=len(rows),early=early,direct=direct,catchup=catchup,actual=direct+catchup,baseline=7*len(rows),max_calls_at_turn=burst)
out={d:{s:replay(d,s) for s in ('train','dev')} for d in ('sparc','cosql')}
(HERE/'lazy.json').write_text(json.dumps(out,indent=1))
print(out)

(HERE/'two_wave.json').write_text(json.dumps({d:{s:replay(d,s,True) for s in ('train','dev')} for d in out},indent=1))
