"""Paired dialogue bootstrap. Repeated scheduling runs share the same test dialogues."""
import numpy as np
import json
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
report={}
for ds in ('sparc','cosql'):
 rows=read(H/f'eval4/paired_dev_{ds}.json')
 calls=read(H/f'calls4_{ds}.json')
 for i,r in enumerate(rows):
  k=f"{r['did']}.{r['tid']}"
  if k in calls:
   for a,item in calls[k].items():
    assert item['previous']==rows[i-1]['sql'][a],(ds,k,a)
 ids=list(dict.fromkeys(r['did'] for r in rows))
 groups={d:[] for d in ids}
 for r in rows:groups[r['did']].append(r)
 def im(a):return np.array([int(all(x['labels'][a]['ts'] for x in g)) for g in groups.values()])
 idx=np.random.default_rng(561).integers(0,len(ids),(10000,len(ids)))
 bas=im('six')
 out={}
 for name in ['on','off']:
  arms=[name+str(i) for i in range(3)]
  values=np.array(list(map(im,arms)))
  shared=np.mean(values,axis=0)
  out[name]=dict(stable_wins=[d for d,x,y in zip(ids,bas,shared) if x==0 and y==1],stable_losses=[d for d,x,y in zip(ids,bas,shared) if x==1 and y==0],variable=[d for d,y in zip(ids,shared) if 0<y<1])
  for key,z in [('vs_six',shared-bas),('vs_on',shared-im('on0')),('edit',im(name+'3')-shared)]:
   out[name][key]=[float(z.mean()*100),*np.percentile(z[idx].mean(1)*100,[2.5,97.5]).tolist()]
 print(ds,out)
 report[ds]=out
(H/'paired.json').write_text(json.dumps(report,indent=2))
