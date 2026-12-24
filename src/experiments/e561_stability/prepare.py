import os
os.environ["MTSQL_PARSER_POLICY"]="fk"
from pathlib import Path
import json,sys
from mtsql.gen.paradigms import _THINK,_extract_sql
from mtsql.gen.parser import structured_postprocess
H=Path(__file__).resolve().parent
OLD=H.parent/'e548b_public_context'
def read(p):return json.loads(p.read_text())
arms=sys.argv[1:]
for ds in ('sparc','cosql'):
 calls={}
 plan=read(H.parent/'e546_public_p7'/f'plan_dev_{ds}.json')
 for k,c in read(OLD/f'calls3_{ds}.json').items():
  w=c['witness']
  db=plan[k.split('.')[0]]['db']
  def extract(t):
   raw=_extract_sql(_THINK.sub('',t or '').strip())
   return structured_postprocess('SQL: '+raw,Path('data')/ds/'database'/db/(db+'.sqlite'))
  old=read(OLD/'requests'/ds/(w['request']+'.json'))
  assert extract(old['text'])==w['sql'],(k,extract(old['text']),w['sql'])
  calls[k]={'witness':w}
  for arm in arms:
   r=read(H/arm/f'{ds}_{k}.json')
   if arm[-1]!='3':assert r['usage']['prompt_tokens']==old['usage']['prompt_tokens'],k
   calls[k][arm]=dict(sql=extract(r['text']),previous=w['previous'])
 if arms:(H/f"calls{os.getenv('ROUND',1)}_{ds}.json").write_text(json.dumps(calls))
 print('validated',ds,len(calls))
