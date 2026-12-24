import sys,json,pickle,collections
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
E=D.parent
ds=sys.argv[1]
sys.path.insert(0,str(E/'e520_fixed_receiver'))
from generate520 import read
sys.path.insert(0,str(E/'e487_causal_pruning'))
from score487 import score_job
from common479 import mirror
from guard import submit
rows=read(D/f'pool0_{ds}.json')
meta=read(E/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
known={}
def job(i,s):return ('train',ds,rows[i]['db'],s,meta[i]['gold'])
for i,t in enumerate(mirror(ds)):
 known[job(i,t['selected'])]=t['labels']['ts']
 for x,ok in zip(t['sqls'],t['correct']):
  if x:known[job(i,x)]=ok
path=D/f'{ds}_grades.pkl'
if path.exists():known.update(pickle.loads(path.read_bytes()))
def grade(sqls):
 missing=sorted({job(i,v) for arr in sqls for i,v in enumerate(arr)}-known.keys())
 print(ds,'uncached',len(missing),flush=True)
 if missing:
  with ProcessPoolExecutor(6) as ex:
   for k,l in ex.map(score_job,missing):known[k]=bool(l['ts'])
 path.write_bytes(pickle.dumps(known))
 return [np.array([int(known[job(i,v)]) for i,v in enumerate(arr)]) for arr in sqls]
six=[r['chosen'] for r in rows]
if not (D/f'train_{ds}.json').exists():
 grade([six]);sys.exit()
n=int((D/f'final_{ds}').read_text())
vote=[r['chosen'] for r in read(D/f'pool{n}_{ds}.json')]
data=read(D/f'train_{ds}.json')
groups=collections.defaultdict(list)
for i,r in enumerate(rows):groups[r['did']].append(i)
all_sql={};report={}
for a in data[0]['actions']:
 pred=list(six if a=='six' else vote);pending=[];events=[]
 for r in data:
  i=r['i']

  selected=r['actions'][a]
  pred[i]=r['base'] if selected=='six' else r[selected]
 for i,row in enumerate(rows):
  if not row['tid']:state=None
  db=row['db']
  pred[i],state,_=submit(row['q'],pred[i],E.parents[1]/'data'/ds/'database'/db/(db+'.sqlite'),state)
  if pred[i]!=vote[i]:events.append(i)
 if a in ('vote','six'):assert pred==(six if a=='six' else vote)
 if a!='six':pending=[r['key'] for r in data if pred[r['i']-1]!=r['prev']]
 all_sql[a]=pred
 report[a]=dict(pending=pending,changed=events)
flags=dict(zip(all_sql,grade(all_sql.values())))
im={a:np.array([min(v[g]) for g in groups.values()]) for a,v in flags.items()}
def pair(x,y):
 diff=x-y
 return [int((diff>0).sum()),int((diff<0).sum())]
for a,v in flags.items():
 res=report[a]
 res.update(qm=round(100*v.mean(),2),im=round(100*im[a].mean(),2))
 for b in ['six','vote','protected']:
  delta=im[a]-im[b]
  res[b]=dict(qm=pair(v,flags[b]),im=pair(im[a],im[b]),ci=np.percentile(np.random.default_rng(564).choice(delta,(10000,len(delta))).mean(1)*100,[2.5,97.5]).round(2).tolist())
 print(ds,a,res['qm'],res['im'],res['six']['im'],res['vote'],res['pending'])
(D/f'results_{ds}.json').write_text(json.dumps(report,indent=2))
# Post-scoring diagnostic. Only actions under study, no reference-driven input changes.
branches={'allow_abstention':six}
direct=vote.copy()
for r in data:
 if r['target'] and r['a']!=r['c']:direct[r['i']]=r['target']
branches['allow_promotion']=direct
reach={}
for action,arr in branches.items():
 y=grade([arr])[0]
 gain=(y>flags['vote'])
 cost=(y<flags['vote'])
 if action=='allow_abstention':
  possible=gain
  combined=y
 else:
  possible=gain|possible
  combined=np.maximum(combined,y)
 def recover(z):
  return int(sum(not im['vote'][j] and np.all(np.maximum(z,flags['vote'])[g]) for j,g in enumerate(groups.values())))
 reach[action]=dict(potential_qm=int(gain.sum()),at_risk_qm=int(cost.sum()),potential_im=recover(y),at_risk_im=int(sum(im['vote'][j] and any(cost[g]) for j,g in enumerate(groups.values()))))
reach['either']=dict(potential_qm=int(possible.sum()),potential_im=recover(combined))
print(ds,reach)
(D/f'reach_{ds}.json').write_text(json.dumps(reach,indent=2))
