"""Paired dialogue bootstrap over fixed repaired pools, in percentage points."""
import json
from pathlib import Path
import numpy as np
from collections import defaultdict
root=Path(__file__).resolve().parent
for ds in ['sparc','cosql']:
    def load(path):return json.loads((root/path/f'paired_dev_{ds}.json').read_text())
    pairs=defaultdict(list)
    sc,priv=load('qall_0'),load('../e548b_public_context/eval3')
    assert len(sc)==len(priv)==dict(sparc=1203,cosql=1007)[ds]
    for a,b in zip(sc,priv):
        assert all(a[k]==b[k] for k in ['db','did','tid'])
        pairs[a['did']].append([sum(a['coverage']['sixsc']),sum(b['coverage']['six'])])
    rng=np.random.default_rng(558)
    rows=[]
    for v in pairs.values():
        hits=np.array(v)
        rows.append([len(v),*(hits>0).sum(0),*(hits==1).sum(0),*(hits>0).all(0)])
    z=np.array(rows)
    def delta(t,n):
        return np.stack([100*(t[...,i+1]-t[...,i])/(t[...,0] if i!=5 else n) for i in [1,3,5]],axis=-1)
    boot=[]
    for _ in range(100):
        ids=rng.integers(len(z),size=(1000,len(z)))
        boot.append(delta(z[ids].sum(1),len(z)))
    print(ds,'N, covered, unique, all turns covered (SC then private)',z.sum(0))
    print('private - SC, lower, upper',np.vstack([delta(z.sum(0),len(z)),np.percentile(np.concatenate(boot),[2.5,97.5],axis=0)]).round(2))
