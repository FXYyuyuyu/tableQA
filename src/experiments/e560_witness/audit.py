import sys,json,pickle,collections
from pathlib import Path
H=Path(__file__).resolve().parent
E=H.parent
D=E/'e552_scale'
sys.path.insert(0,str(E/'e278_train_testsuite'))
import gen as G
from common479 import execute
def read(p):return json.loads(p.read_text())
def pk(p):return pickle.loads(p.read_bytes())
def freeze():
 cache=pk(D/'qall_0/work_cache.pkl')
 lookup=collections.defaultdict(list)
 for (kind,arg),v in cache.items():
  if kind=='robust' and v['value']:
   key,i,db,sqls,allq=arg
   lookup[key.split(':')[0],i,db].append((allq,v['value']))
 out=[]
 for ds in ('sparc','cosql'):
  rows=read(D/f'qall_0/paired_dev_{ds}.json')
  for k in ('8','4','14'):
   sites=read(D/f'sites_{k}_{ds}.json')
   if k=='8':
    proxy=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    core=pk(E/'e553_direct'/f'{ds}.pkl')[0]
   else:proxy,core=pk(D/f'private_{k}_{ds}.pkl')
   n=0
   for i,a in enumerate(rows):
    t=core[i];d=str(t['did']);j=t['tid'];db=t['db']
    assert (d,j,db)==(str(a['did']),a['tid'],a['db'])
    if not j or f'{d}.{j}' in sites:continue
    win=a['sql']['six'+k]
    qs=[c['sql'] for c in t['cands'][:6]]
    orig=execute(ds,db,win)[1]
    if orig is None:continue
    others=[x for x,q in enumerate(qs) if q and q!=win and execute(ds,db,q)[1]==orig]
    if not others:continue
    allq=[v['sql'] for v in proxy[i]['cands'][:6] if v['sql']]
    sig=next((v for pool,v in lookup[ds,i,db] if G.sql_literals(pool)==G.sql_literals(allq)),{})
    pairs=[]
    for x in others:
     q=qs[x]
     if win not in sig or q not in sig:continue
     diff=[z for z,(l,r) in enumerate(zip(sig[win],sig[q])) if l!=None and r!=None and l!=r]
     if diff:pairs.append((x,diff))
    pairs.sort(key=lambda p:(-qs.count(qs[p[0]]),-len(p[1]),p[0]))
    row=dict(k=k,ds=ds,d=d,j=j,i=i,db=db,others=others,pairs=pairs,checked=[x for x in others if win in sig and qs[x] in sig])
    if pairs:
     x,diff=pairs[0];z=diff[0]
     def sample(q):
      vals=sig[q][z];alt=sig[qs[x] if q==win else win][z]
      extra=collections.Counter(vals)-collections.Counter(alt)
      return dict(count=len(vals),excess_rows=list(extra.items())[:2])
     row.update(a=win,b=qs[x],left=sample(win),right=sample(qs[x]),questions=[v['q'] for v in core[i-j:i+1]],prev=rows[i-1]['sql']['six'+k])
     n+=1
    out.append(row)
   print(ds,k,n,flush=True)
 (H/'frozen.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':freeze()
