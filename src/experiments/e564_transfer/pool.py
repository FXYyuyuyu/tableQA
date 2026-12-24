import sys,json,pickle,os
from pathlib import Path
H=Path(__file__).resolve().parent
EX=H.parent
ds=sys.argv[1];n=int(sys.argv[2])
sys.path.insert(0,str(EX/'e520_fixed_receiver'))
from generate520 import read,write
sys.path.insert(0,str(EX/'e487_causal_pruning'))
from score487 import ARCHIVE, frozen_system, select_rows
from common479 import execute,groups
meta=read(EX/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
snap={r['did']:r for r in map(json.loads,open(ARCHIVE/f'dialogs_{ds}.jsonl'))}
file=H/f'{ds}.pkl'
cache=pickle.loads((file if file.exists() else ARCHIVE/'candidate_cache.pkl').read_bytes())
calls=read(H/f'calls{n}_{ds}.json') if n else {}
prev=read(H/f'pool{n-1}_{ds}.json') if n else []
alter={k.split('.')[0] for k in calls if n==1 or calls[k]['request']!=read(H/f'calls{n-1}_{ds}.json')[k]['request']}
inputs=[];jobs=set()
for i,r in enumerate(meta):
 d,t=r['did'],r['tid']
 if n and d not in alter:continue
 raw=[v['pred_sql'] for v in snap[d]['turns'][t]['arms']['independent']['chains'][:6]]
 key=f'{d}.{t}'
 if key in calls:raw.append(calls[key]['sql'] or '')
 inputs.append((i,r,{'system':raw}))
 jobs.update((ds,q,r['gold'],r['db']) for q in raw)
print(ds,len(inputs),len(jobs-cache.keys()),flush=True)
if inputs:
 empty=next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])
 for k in jobs-cache.keys():
  if not k[1]:cache[k]=empty
 scored=select_rows(ds,inputs,jobs,['system'],cache,{ds:{'S':frozen_system()}})
 file.write_bytes(pickle.dumps(cache))
 if not prev:prev=[None]*len(meta)
 for (i,_,_),r in zip(inputs,scored):
  prev[i]={**{k:r[k] for k in ['db','q','tid','did']},**r['arms']['system']}
write(H/f'pool{n}_{ds}.json',prev)
if not n:
 sites={}
 for r in prev:
  if not r['tid'] or r['q'].strip()=='* I have left the chat *':continue
  qs=r['slots'];db=r['db'];top=groups(ds,db,qs,range(6))[:2]
  if len(top)<2 or len(top[1])<2 or len(top[0])-len(top[1])>1:continue
  opts=[qs[g[0]] for g in top]
  if all(execute(ds,db,s)[0]=='ok' for s in opts):
   sites[f"{r['did']}.{r['tid']}"]=dict(db=db,options=opts,sizes=list(map(len,top)))
 write(H/f'sites_{ds}.json',sites);print('sites',len(sites))
