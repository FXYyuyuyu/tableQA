from pathlib import Path
import pickle,json
from common479 import execute
H=Path(__file__).resolve().parent
E=H.parent
S=E/'e561_stability'
def read(p):return json.loads(p.read_text())
import os
scale=os.environ.get('SCALE','8')
step={'4':2,'14':3,'8':4}[scale]
where=S/'eval4' if scale=='8' else E/'e552_scale'/f'q{scale}_{step}'
prefix='' if scale=='8' else scale+'_'
six='six' if scale=='8' else 'six'+scale
arms=['on0','witness','off0','off1','off2','on3'] if scale=='8' else ['pub'+scale]
def generate():
 results=[]
 for ds in ['sparc','cosql']:
  rows=read(where/f'paired_dev_{ds}.json')
  formal,r4=pickle.loads((E/f'e553_direct/{ds}.pkl').read_bytes())
  sites=read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
  calls=read(S/f'calls4_{ds}.json')
  if scale!='8':
   _,formal=pickle.loads((E/f'e552_scale/private_{scale}_{ds}.pkl').read_bytes())
   records=read(E/f'e552_scale/calls_{scale}_{step}_{ds}.json')
   calls={k:{arms[0]:v['witness']} for k,v in records.items()}
   roster=read(E/f'e552_scale/sites_{scale}_{ds}.json')
  for i,(r,f) in enumerate(zip(rows,formal)):
   d,t,db=r['did'],r['tid'],r['db'];key=f'{d}.{t}'
   assert (d,t,db)==(f['did'],f['tid'],f['db'])
   if key not in calls:continue
   site=sites[d]['sites'][str(t)] if scale=='8' else roster[key]
   opts=site['options']
   def sig(sql):return execute(ds,db,sql)[1]
   groups=list(map(sig,opts))
   assert None not in groups and groups[0]!=groups[1]
   def index(sql):
    s=sig(sql)
    return groups.index(s) if s in groups else -1
   pool=[c['sql'] for c in f['cands'][:6]]
   indices=list(map(index,pool))
   for arm in arms:
    x=calls[key][arm]
    base=r['sql'][six];vote=r['sql'][arm]
    a,b,c=map(index,[base,vote,x['sql']])
    other=[j for j,n in enumerate(indices) if n==c and c>=0]
    slot=other[0] if other else None
    results.append(dict(ds=ds,i=i,key=key,arm=arm,q=f['q'],prev=x['previous'],base=base,vote=vote,pac=x['sql'],a=a,b=b,c=c,slot=slot,target=pool[slot] if other else None,size=site.get('size',site.get('sizes')),other_slot=next((u for u,n in enumerate(indices) if a>=0 and n==1-a),None),pool=pool,options=opts))
 (H/(prefix+'inputs.json')).write_text(json.dumps(results,indent=1))
if __name__=='__main__':generate()
