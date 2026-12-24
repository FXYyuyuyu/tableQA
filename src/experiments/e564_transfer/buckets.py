"""Offline attribution of PAC gains by observable private vote split."""
from pathlib import Path
from collections import defaultdict
import json,pickle
D=Path(__file__).resolve().parent
out={}
for ds in ['sparc','cosql']:
 data=json.loads((D/f'train_{ds}.json').read_text())
 meta=json.loads((D.parent/f'e383_baseline_interface/pool_{ds}_scoped_values.json').read_text())
 known=pickle.loads((D/f'{ds}_grades.pkl').read_bytes())
 def score(i,q):return int(known[('train',ds,meta[i]['db'],q,meta[i]['gold'])])
 pool=json.loads((D/f'pool0_{ds}.json').read_text())
 poolv=json.loads((D/f"pool{(D/f'final_{ds}').read_text()}_{ds}.json").read_text())
 def flags(rows):return [score(i,r['chosen']) for i,r in enumerate(rows)]
 a,b=flags(pool),flags(poolv)
 groups=defaultdict(list)
 for i,r in enumerate(pool):groups[r['did']].append(i)
 def paired(t,u):return [sum(x>y for x,y in zip(t,u)),sum(x<y for x,y in zip(t,u))]
 def im(x):return [min(x[i] for i in g) for g in groups.values()]
 out[ds]={}
 for size in sorted(set(tuple(r['size']) for r in data)):
  ids=[r['i'] for r in data if tuple(r['size'])==size]
  c=a.copy()
  for i in ids:c[i]=b[i]
  out[ds][str(size)]=dict(n=len(ids),qm=paired(c,a),im=paired(im(c),im(a)))
 print(ds,out[ds])
(D/'buckets.json').write_text(json.dumps(out,indent=2))
