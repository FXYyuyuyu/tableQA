"""Select a single shared native portfolio per size on train databases only."""
import itertools,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=next(HERE.parent.glob('e498_*'))
def read(split,ds):return json.loads((BASE/f'features_{split}_{ds}.json').read_text())
dev={ds:read('dev',ds) for ds in ('sparc','cosql')}
excluded={r['db'] for rows in dev.values() for r in rows}
train={ds:[r for r in read('train',ds) if r['db'] not in excluded] for ds in dev}
def measure(rows,slots):
    outcomes=[];cover=[];starts=[]
    for i,r in enumerate(rows):
        if not r['tid']:starts.append(i)
        gs=[[k for k in g['slots'] if k in slots] for g in r['g']]
        g=max((s for s in gs if s),key=lambda s:(len(s),-s[0]),default=[])
        outcomes.append(bool(g and r['flags'][g[0]]));cover.append(any(r['flags'][k] for k in slots))
    y=np.array(outcomes);return y,np.logical_and.reduceat(y,starts),np.array(cover)
def flips(a,b):return [[int((x&~y).sum()),int((y&~x).sum())] for x,y in zip(a,b)]
out={}
for size in range(3,8):
    def score(slots):
        vals=[measure(rows,slots) for rows in train.values()]
        return tuple(sum(v[i].mean() for v in vals) for i in range(3))
    slots=max(itertools.combinations(range(7),size),key=score)
    out[size]=dict(slots=[i+1 for i in slots],dev={ds:flips(measure(rows,slots),measure(rows,range(7))) for ds,rows in dev.items()})
(HERE/'sizes.json').write_text(json.dumps(out,indent=1))
