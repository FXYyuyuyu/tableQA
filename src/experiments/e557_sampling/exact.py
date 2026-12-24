"""Exact percentile endpoints for the paired empirical bootstrap on binary IM scores."""
import numpy as np,csv
from pathlib import Path
H=Path(__file__).resolve().parent
rows=list(csv.DictReader((H/'paired_im.csv').open()))
def mass(r):
    w,l,n=map(int,[r['win'],r['loss'],r['N']])
    p=np.array([l,n-w-l,w],dtype=float)/n
    q=np.array([1.])
    for _ in range(n):q=np.convolve(q,p)
    return q
for r in rows:
    if r['ds']=='pooled':
        a,b=[x for x in rows if x['ds']!='pooled' and (x['before'],x['after'])==(r['before'],r['after'])]
        q=np.convolve(mass(a),mass(b))
    else:q=mass(r)
    n=int(r['N']);assert len(q)==2*n+1 and abs(sum(q)-1)<1e-9
    low,high=(np.searchsorted(q.cumsum(),[.025,.975])-n)*100/n
    r.update(exact_boot_low=round(low,4),exact_boot_high=round(high,4))
    if r['before']=='select6':print(r)
with (H/'exact_bootstrap.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
