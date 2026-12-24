"""Separate policy computation from offline scoring."""
from probe import D,E,read,execute,freeze
import sys,re,json
sys.path[:0]=[str(E/'e562_authority'),str(E/'e563_consistency')]
import strict,authority
authority.check=strict.check
def prepare(ds,n):
 rows=read(D/f'pool{n}_{ds}.json');six=read(D/f'pool0_{ds}.json')
 calls=read(D/f'calls{n}_{ds}.json')
 sites=read(D/f'sites_{ds}.json')
 data=[]
 for i,(r,b) in enumerate(zip(rows,six)):
  key=f"{r['did']}.{r['tid']}"
  if key not in calls:continue
  x=calls[key];opt=sites[key]['options'];db=r['db']
  assert x['previous']==rows[i-1]['chosen']
  assert b['slots']==r['slots'][:6]
  sig=lambda q:execute(ds,db,q)[1]
  groups=list(map(sig,opt))
  def index(s):
   y=sig(s)
   return groups.index(y) if y in groups else -1
  a,v,c=map(index,[b['chosen'],r['chosen'],x['sql']])
  ids=list(map(index,b['slots']))
  sc=re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$',x['response'])
  item=dict(key=key,i=i,ds=ds,db=db,arm='train',q=r['q'],prev=x['previous'],base=b['chosen'],vote=r['chosen'],pool=b['slots'],pac=x['sql'],a=a,b=v,c=c,options=opt,size=sites[key]['sizes'],rewrite=sc[1] if sc else '',target=b['slots'][ids.index(c)] if c>=0 else None,other_slot=ids.index(1-a) if a>=0 else None)
  authority.decide(item)
  item['actions']['strict']=item['actions']['both']
  data.append(item)
 for src in ['confirm','deictic']:
  text=(E/f'e563_consistency/{src}.py').read_text()
  text=re.sub(r'^data=read.*$|^\(D/.*$','',text,flags=re.M)
  exec(compile(text,src,'exec'),dict(data=data))
 freeze(data,'train_'+ds)
if __name__=='__main__':
 ds=sys.argv[1]
 prepare(ds,int((D/f'final_{ds}').read_text()))
