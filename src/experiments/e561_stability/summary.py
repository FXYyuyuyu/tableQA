import os
from pathlib import Path
import json,collections,statistics
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
out={}
for ds in ('sparc','cosql'):
 data=read(H/('eval'+os.getenv('ROUND','1'))/f'paired_dev_{ds}.json')
 saved=read(H.parent/f'e548b_public_context/eval3/paired_dev_{ds}.json')
 calls=read(H/('calls'+os.getenv('ROUND','1')+f'_{ds}.json'))
 assert len(data)==len(saved) and all(x['sql'][k]==y['sql'][k] for x,y in zip(data,saved) for k in ('six','witness'))
 def hit(r,k):return int(r['labels'][k]['ts'])
 def im(k):
  return [min(hit(x,k) for x in g) for g in groups.values()]
 groups=collections.defaultdict(list)
 for r in data:groups[r['did']].append(r)
 out[ds]={}
 for a in data[0]['labels']:
  z=im(a)
  changes=sum(r['sql'][a]!=r['sql']['witness'] for r in data)
  mismatches=[key for i,r in enumerate(data) if (key:=f"{r['did']}.{r['tid']}") in calls and a in calls[key] and calls[key][a]['previous']!=data[i-1]['sql'][a]]
  result=dict(qm=100*sum(hit(r,a) for r in data)/len(data),im=100*sum(z)/len(z),wins=sum(x>y for x,y in zip(z,im('six'))),losses=sum(x<y for x,y in zip(z,im('six'))),changed=changes,prior_mismatch=mismatches)
  if a in next(iter(calls.values())):
   result['sql_change']=sum(c['witness']['sql']!=c[a]['sql'] for c in calls.values())
   result['pac_correct']=sum(r['coverage'][a][-1] for r in data if len(r['coverage'][a])==7)
  out[ds][a]=result
  print(ds,a,round(result['qm'],2),round(result['im'],2),result['wins'],result['losses'],changes,len(mismatches),result.get('sql_change'),result.get('pac_correct'))
 for name in ('on','off'):
  arms=[name+str(j) for j in range(3)]
  if not all(k in out[ds] for k in arms):continue
  print(name,'varying SQL',sum(len(set(c[k]['sql'] for k in arms))>1 for c in calls.values()),'varying finals',sum(len(set(r['sql'][k] for k in arms))>1 for r in data))
  for m in ('qm','im'):
   values=[out[ds][k][m] for k in arms]
   print(m,statistics.mean(values),statistics.stdev(values))
(H/'summary.json').write_text(json.dumps(out,indent=1))
