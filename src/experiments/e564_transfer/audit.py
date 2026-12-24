"""Check actual request records, bank exclusion and rolling histories."""
import json,sys,collections
from pathlib import Path
D=Path(__file__).resolve().parent
E=D.parent
sys.path.insert(0,str(E/'e548b_public_context'))
from retrieve import bank
def read(f):return json.loads((D/f).read_text())
out={}
for ds in ['sparc','cosql']:
 n=int((D/f'final_{ds}').read_text())
 sites=read(f'sites_{ds}.json')
 calls=read(f'calls{n}_{ds}.json')
 pool=read(f'pool{n}_{ds}.json')
 prev={f"{r['did']}.{r['tid']}":pool[i-1]['chosen'] for i,r in enumerate(pool) if r['tid']}
 assert set(calls)==set(sites)
 req=[]
 for k,c in calls.items():
  assert len(set(c['selected']))==4 and all(bank[i]['db']!=sites[k]['db'] for i in c['selected'])
  assert prev[k]==c['previous']
  req.append(read('requests/Qwen3-8B/'+ds+'/'+c['request']+'.json'))
 assert all(r['model']=='Qwen3-8B' for r in req)
 out[ds]=dict(turns=len(pool),dialogs=sum(r['tid']==0 for r in pool),logical=len(req),unique_requests=len(list((D/'requests/Qwen3-8B'/ds).glob('*.json'))),finish=collections.Counter(r['finish'] for r in req),passes=n,**{k:sum(r['usage'][k] for r in req) for k in ('prompt_tokens','completion_tokens')})
 print(ds,out[ds])
(D/'audit.json').write_text(json.dumps(out,indent=2))
