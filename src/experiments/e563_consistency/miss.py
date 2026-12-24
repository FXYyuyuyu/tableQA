"""Post-score analysis of missed IM opportunities, including still-correct dialogues."""
import json,collections,sys
from pathlib import Path
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
for name,arm,prefix,base in [('e552_scale/q4_2','pub4','4_','six4'),('e561_stability/eval4','on0','','six'),('e552_scale/q14_3','pub14','14_','six14')]:
 for ds in ['sparc','cosql']:
  rows=read(H.parent/name/f'paired_dev_{ds}.json')
  errors=collections.Counter(r['did'] for r in rows if not r['labels'][arm]['ts'])
  private=collections.Counter(r['did'] for r in rows if not r['labels'][base]['ts'])
  for c in read(H/(prefix+'blind.json')):
   if c['ds']!=ds or c['arm']!=arm:continue
   r=rows[c['i']];d=r['did']
   if private[d]==0 and not r['labels'][arm]['ts']:
    print(arm,ds,c['key'],c['q'][-80:],c['audit']['rewrite'],c['actions']['strict'])
