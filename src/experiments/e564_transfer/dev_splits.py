"""Transfer mirror vote splits to pre-existing dev trajectories, without regenerating."""
from pathlib import Path
import sys,json,collections
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'e562_authority'))
from build import where,prefix,six,arms,read,scale
arm=arms[0]
data=read(D/(prefix+'dev.json'))
out={}
for ds in ('sparc','cosql'):
 rows=read(where/f'paired_dev_{ds}.json')
 groups=collections.defaultdict(list)
 for i,r in enumerate(rows):groups[r['did']].append(i)
 def flags(name):return [int(r['labels'][name]['ts']) for r in rows]
 def pair(b,a):return [sum(x>y for x,y in zip(b,a)),sum(x<y for x,y in zip(b,a))]
 def im(c):return [min(c[i] for i in g) for g in groups.values()]
 a,b=flags(six),flags(arm)
 out[ds]={}
 for split in ((2,2),(3,2),(3,3)):
  ids=[r['i'] for r in data if r['ds']==ds and tuple(r['size'][:2])==split]
  c=a.copy()
  for i in ids:c[i]=b[i]
  out[ds][str(split)]=dict(n=len(ids),qm=pair(c,a),im=pair(im(c),im(a)))
 assert sum(v['n'] for v in out[ds].values())==sum(r['ds']==ds for r in data)
 print(scale,ds,out[ds])
(D/(prefix+'dev_splits.json')).write_text(json.dumps(out,indent=2))
