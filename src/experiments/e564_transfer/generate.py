"""e552 native PAC; replace only the bank ranking universe with out-of-db entries."""
from pathlib import Path
import sys,os,time
os.environ['MTSQL_PARSER_POLICY']='fk'
args=sys.argv[1:]
sys.argv=['generate.py','8',*args]
source=(Path(__file__).resolve().parent.parent/'e552_scale/public.py').read_text().split("if size=='8':\n    ref=")[0]
source=source.replace("if size=='8' else H/","if False else H/").replace("if size=='8':","if False:").replace("order=lexical(q)","order=[i for i in lexical(q) if bank[i]['db']!=tls.db]")
exec(compile(source,'e552_adapt','exec'))
tok,cfg,prompt=g.setup(ds,'dev')
clients=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=900,max_retries=1) for p in [8017,8018]]
for _ in range(300):
 try:
  if all(c.models.list().data[0].id==model for c in clients):break
 except Exception:time.sleep(2)
else:raise RuntimeError('services')
for _ in range(500):
 if (H/f'sites_{ds}.json').exists():break
 time.sleep(1)
sites=g.read(H/f'sites_{ds}.json')
pool=g.read(H/f'pool{step-1}_{ds}.json')
previous={};questions={}
for r in pool:
 d=r['did'];t=r['tid']
 questions.setdefault(d,[]).append(r['q'])
 previous[d,t]=r['chosen']
cache=g.read(H/f'calls{step-1}_{ds}.json') if step>1 else {}
def work(k):
 d,t=k.split('.');t=int(t)
 sql=previous[d,t-1]
 if k in cache and cache[k]['previous']==sql:return k,cache[k]
 qs=questions[d][:t+1];db=sites[k]['db'];opts=sites[k]['options']
 tls.db=db
 new=examples(qs,sql,opts)
 assert len(new)==4 and all(bank[i]['db']!=db for i in new)
 tls.edit=(lexical(' '.join(qs))[:4],new,qs,sql)
 hint=g.message(ds,d,db,t,opts,set(),' '.join(qs),qs[-1])
 v=ask(d,t,db,qs,hint,clients,tok,cfg,prompt)
 v.update(previous=sql,selected=new)
 print('done',k,flush=True)
 return k,v
with ThreadPoolExecutor(28) as pool:results=dict(pool.map(work,sites))
g.write(H/f'calls{step}_{ds}.json',results)
