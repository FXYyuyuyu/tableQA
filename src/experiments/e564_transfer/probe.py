"""Use only schema and private SQL literals. No reference labels."""
from pathlib import Path
import json,sys,re,sqlite3,time
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
E=D.parent
sys.path.insert(0,str(E/'e278_train_testsuite'))
import gen as G
from common479 import execute
from functools import lru_cache
def read(p):return json.loads(p.read_text())
def probe(r):
 db=r['db'];ds=r['ds'];pool=r['pool'];p=r['pac']
 if not p or r['c']<0:return []
 sqls=list(dict.fromkeys(pool+[r['base'],r['vote'],p]))
 sig=lambda s:execute(ds,db,s)[1]
 anchor=sig(p)
 if anchor is None:return []
 active={s for s in sqls if s and sig(s)==anchor}
 lits=G.sql_literals(pool)
 for i in range(8):
  try:con=G.build(db,lits,f"infer-{r['i']}-{i}")
  except (KeyError,sqlite3.Error):return []
  def run(q):
   deadline=time.monotonic()+1.5
   con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
   try:
    cur=con.execute(q);z=cur.fetchmany(20001)
    if len(z)>20000:return None
    return len(cur.description),sorted(tuple(map(repr,row)) for row in z)
   except sqlite3.Error:return None
  try:
   expected=run(p)
   if expected is None:return []
   active={s for s in active if s==p or run(s)==expected}
  finally:con.close()
 return sorted(active)
def pair_probe(r):
 right=probe(r)
 left=None
 if r['a']>=0 and r['c']>=0 and r['a']!=r['c'] and right:
  left=probe(dict(r,pac=r['base'],c=r['a']))
 return right,left
def rules(r,pair):
 robust,left=pair
 base=r['actions']['combined'];n=sum(q in robust for q in r['pool'])
 promote=r['a']>=0 and r['b']==r['a'] and r['c']>=0 and r['c']!=r['a'] and n>=2 and r['target'] in robust
 veto=r['a']!=r['b'] and r['b']==r['c'] and r['b']>=0 and (n==0 or r['vote'] not in robust)
 r['support']=n
 m=sum(q in left for q in r['pool']) if left else None
 r['base_support']=m
 relative=base
 if base=='vote' and m is not None:
  if promote and n>m:relative='target'
  if r['b']==r['c'] and m>n and r['vote'] not in robust:relative='six'
 r['actions']=dict(vote='vote',six='six',relative=relative,strict=r['actions']['strict'],protected=base,no_rewrite=r['actions']['no_rewrite'],boost='target' if promote and base=='vote' else base,veto='six' if veto and base=='vote' else base,stress=('target' if promote else 'six' if veto else 'vote') if base=='vote' else base)
def freeze(data,name):
 with ProcessPoolExecutor(6) as ex:
  for r,s in zip(data,ex.map(pair_probe,data)):rules(r,s)
 (D/f'{name}.json').write_text(json.dumps(data))
if __name__=='__main__':
 for pre,arm in [('4_','pub4'),('','on0'),('14_','pub14')]:
  data=[r for r in read(E/f'e563_consistency/{pre}deictic.json') if r['arm']==arm]
  for ds in ('sparc','cosql'):
   table=read(E/f'e273_select_train/cache_dev_e335ng_{ds[0]}.json')
   for r in data:
    if r['ds']==ds:r['db']=table[r['i']]['db']
  freeze(data,pre+'dev')
