"""Validate execution and antecedents for deictic branch and the control."""
from pathlib import Path
import json,re
D=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
for pre in ['4_','','14_']:
 data=read(D/(pre+'deictic.json'))
 scores=read(D/(pre+'deictic_results.json'))
 for arm,res in scores.items():
  assert res['combined']['changes']==res['no_rewrite']['changes']
  assert res['combined']['prefix']==res['no_rewrite']['prefix']
  for k in res['combined']['prefix']:
   ds=arm[:5]
   did,t=k.split('.')
   items={r['key']:r for r in data if r['ds']==ds and r['arm']=='pub4'}
   prev=items[did+'.'+str(int(t)-1)]
   target=prev['base'] if prev['actions']['combined']=='six' else prev['other']
   for n,sql in enumerate([items[k]['prev'],target]):
    response=read(D/f'paired_{ds}_{k}_{n}.json')
    assert response['previous']==sql
    assert response['sql']==items[k]['pac'],(ds,k,n,response['sql'],items[k]['pac'])
    if n==1:
     assert items[k]['actions']['combined']=='vote'
     assert items[k]['vote']==items[k]['base'] or items[k]['vote']==items[k]['pac']
   print('matched SQL',ds,k)
  if arm.endswith(('pub4','pub14','on0')):
   print(arm,res['combined'])
