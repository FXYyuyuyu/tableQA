import sys
from pathlib import Path
sys.argv=sys.argv[:1]
import prepare as p
for name in ('on','off'):
 for idx in range(4):
  x=list((p.H/(name+str(idx))).glob('*.json'))
  if not x:continue
  n=m=0
  for f in x:
   ds,k=f.stem.split('_')
   item=p.read(p.OLD/f'calls3_{ds}.json')[k]['witness']
   p.db=p.read(p.H.parent/'e546_public_p7'/f'plan_dev_{ds}.json')[k.split('.')[0]]['db']
   p.ds=ds
   n+=p.extract(p.read(f)['text'])!=item['sql']
   m+=p.read(f)['usage']['prompt_tokens']!=p.read(p.OLD/'requests'/ds/(item['request']+'.json'))['usage']['prompt_tokens']
  print(name,idx,len(x),n,m)
