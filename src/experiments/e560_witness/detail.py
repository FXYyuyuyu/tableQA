import json,collections,csv
from pathlib import Path
import sqlglot
from sqlglot import exp
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def parts(q):
 a=sqlglot.parse_one(q,read='sqlite')
 if not isinstance(a,exp.Select):return {}
 return {key:str(a.args.get(key)).lower() for key in ['from','from_','joins','where','group','having','order','limit','expressions','distinct']}
def tag(r):
 try:a,b=parts(r['a']),parts(r['b'])
 except Exception:return 'complex'
 if not a or not b:return 'complex'
 diff=[k for k in a if a[k]!=b[k]]
 labels=dict(source=['from','from_','joins'],filter=['where'],grain=['group','having'],rank=['order','limit'],output=['expressions','distinct'])
 return '+'.join(k for k,l in labels.items() if set(l)&set(diff)) or 'other'
for ds in ['sparc','cosql']:
 rows=read(H.parent/f'e552_scale/qall_0/paired_dev_{ds}.json')
 errors=collections.Counter(a['did'] for a in rows if not a['labels']['six8']['ts'])
 cases=[]
 for r in read(H/'frozen.json'):
  if r['ds']!=ds or r['k']!='8' or not r['pairs']:continue
  a=rows[r['i']]; y=int(a['labels']['six8']['ts']);z=int(a['coverage']['six8'][r['pairs'][0][0]])
  cases.append(dict(did=r['d'],turn=r['j']+1,i=r['i'],kind=tag(r),win=int(z>y),loss=int(z<y),save=int(z>y and errors[r['d']]==1),risk=int(z<y and not errors[r['d']]),question=r['questions'][-1],original=r['a'],alternative=r['b']))
 for key in ['save','risk']:
  print(ds,key,collections.Counter(a['kind'] for a in cases if a[key]))
 for a in cases:
  for s in range(3):
   p=H/'calls'/f"{ds}-{a['i']}-{s}.json"
   if p.exists():a[str(s)]=int(read(p)['switch'])
 with open(H/f'cases_{ds}.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in cases for k in a)));w.writeheader();w.writerows(cases)
