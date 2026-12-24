"""Fixed trajectory audit only. No TS labels feed a decision."""
import json,csv,collections
from pathlib import Path
H=Path(__file__).resolve().parent
D=H.parent/'e552_scale'
import sys,pickle
sys.path.insert(0,str(H.parent/'e479_constraint_sharing'))
from common479 import groups as vote,execute
rows=[]
for k,p in [('4','q4_2'),('8','qall_0'),('14','q14_3')]:
 for ds in ('sparc','cosql'):
  r=json.loads((D/p/f'paired_dev_{ds}.json').read_text())
  sites=json.loads((D/f'sites_{k}_{ds}.json').read_text())
  groups=collections.defaultdict(list)
  for a in r:groups[a['did']].append(a)
  def f(a,n):return int(a['labels'][n+k]['ts'])
  pool=json.loads((D.parent/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json').read_text()) if k=='8' else pickle.loads((D/f'private_{k}_{ds}.pkl').read_bytes())[0]
  index={(str(x['did']),x['tid']):x for x in pool}
  c=collections.Counter()
  for u in groups.values():
   baseline=all(f(a,'six') for a in u)
   coverable=all(f(a,'six') or any(a['coverage']['six'+k]) for a in u)
   errors=[a for a in u if not f(a,'six')]
   def triggered(a):return str(a['did'])+'.'+str(a['tid']) in sites
   c['im_win']+=int(not baseline and all(f(a,'pub') for a in u))
   c['im_loss']+=int(baseline and not all(f(a,'pub') for a in u))
   if errors and coverable and errors[0]['tid']>0:
    c['coverable_follow']+=1
    if all(map(triggered,errors)):c['reachable']+=1
    if len(errors)==1 and not triggered(errors[0]):
     c['outside_single']+=1
     a=errors[0]; x=index[str(a['did']),a['tid']]
     sqls=[v['sql'] for v in x['cands'][:6]]
     gs=vote(ds,x['db'],sqls,range(6))
     win=execute(ds,x['db'],a['sql']['six'+k])[1]
     ok=[idx for idx,g in enumerate(gs) if any(a['coverage']['six'+k][j] for j in g)]
     same=any(execute(ds,x['db'],sqls[gs[i][0]])[1]==win for i in ok)
     if same:c['same_result']+=1
     elif len(gs)>=2 and len(gs[0])-len(gs[1])<=1:c['close']+=1
     else:c['other']+=1
   for a in u:
    if not triggered(a):continue
    s=a['coverage']['pub'+k]
    assert len(s)==7 and s[:-1]==a['coverage']['six'+k]
    c['calls']+=1
    b=f(a,'six');t=f(a,'pub');h=int(s[-1])
    if not b and any(s[:-1]):
     c['miss']+=1;c['arb_right']+=h;c['both']+=h*t;c['flipped']+=t
    c['risk']+=b;c['arb_wrong']+=b*(1-h);c['loss']+=b*(1-t)
    if len(errors)==1 and not b and any(s[:-1]):
     c['single']+=1;c['right_single']+=h;c['submitted_single']+=t
  rows.append(dict(model=k,dataset=ds,**c))
with open(H/'audit.csv','w') as out:
 w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),restval=0);w.writeheader();w.writerows(rows)
