"""Rebuild only affected e552 requests, including fresh matched controls."""
from pathlib import Path
import json,sys,urllib.request,time,os
D=Path(__file__).resolve().parent
os.environ['MTSQL_PARSER_POLICY']='fk'
__file__=str(D.parent/'e552_scale/public.py')
ds=sys.argv[1]
sys.argv=[__file__,'4',ds,'3']
src=Path(__file__).read_text().split('with ThreadPoolExecutor(16) as pool:')[0]
src=src.replace('ports=(8017,8017) if size==\'14\' else (8017,8018)','ports=(8027,8027)').replace('    assert all(c.models.list().data[0].id==model for c in clients)','    pass').replace("folder.mkdir(exist_ok=True,parents=True)","folder=D/'requests'/ds;folder.mkdir(exist_ok=True,parents=True)")
exec(compile(src,__file__,'exec'))
data={r['key']:r for r in g.read(D/'4_projection.json') if r['ds']==ds}
jobs={}
for r in data.values():
 did,t=r['key'].split('.')
 k=did+'.'+str(int(t)+1)
 if r['actions']['combined']==r['actions']['strict'] or k not in data:continue
 new=r['target'] if r['actions']['combined']=='target' else r['base']
 jobs[k]=[data[k]['prev'],new]
for _ in range(300):
 try:
  if json.load(urllib.request.urlopen('http://localhost:8027/v1/models'))['data'][0]['id']==model:break
 except OSError:time.sleep(2)
else:raise RuntimeError('service')
cache={}
for k,prevs in jobs.items():
 did,t=k.split('.')
 for n,prev in enumerate(prevs):
  prior[did+'.'+str(int(t)-1)][arm]=prev
  item=work(k)[1]['witness']
  g.write(D/f'paired_{ds}_{k}_{n}.json',item)
  print(ds,k,n,item['sql']==data[k]['pac'],item['sql'],flush=True)
