import sys,os,json,urllib.request,time,concurrent.futures
from pathlib import Path
os.environ['MTSQL_PARSER_POLICY']='fk'
H=Path(__file__).resolve().parent
OLD=H.parent/'e548b_public_context'
sys.path.insert(0,str(OLD))
from retrieve import demos,lexical,shape,pattern,features,jac,bank,_toks
from mtsql.gen.paradigms import _THINK,_extract_sql
from mtsql.gen.parser import structured_postprocess
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
def read(p):return json.loads(p.read_text())
s=(H.parent/'e552_scale/public.py').read_text()
exec(s[s.index('def examples'):s.index('g.native.SingleCall.chat=')])
suffix=(H/'run.py').read_text().split("messages[0]['content']+=")[1].splitlines()[0].strip()[1:-1]
n=int(sys.argv[1])
jobs=[]
for ds in ('sparc','cosql'):
 calls=read(H/f'calls{n-1}_{ds}.json')
 data=read(H/f'eval{n-1}/paired_dev_{ds}.json')
 plan=read(H.parent/'e546_public_p7'/f'plan_dev_{ds}.json')
 rows=read(H.parent/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
 for i,r in enumerate(data):
  d,t=r['did'],r['tid'];key=f'{d}.{t}'
  if key not in calls:continue
  w=calls[key]['witness']
  for a,item in calls[key].items():
   prior=data[i-1]['sql'][a]
   if item['previous']==prior:continue
   req=read(H/f"{ds}_{w['request']}.json")
   msgs=req['messages']
   qs=[q['q'] for q in rows[i-t:i+1]]
   new=examples(qs,prior,plan[d]['sites'][str(t)]['options'])
   before=msgs[-1]['content']
   orig=demos(w['selected'])
   anchor='Previous SQL: '+w['previous']+'\n\nCurrent question: '
   assert before.count(orig)==1 and before.count(anchor)==1
   msgs[-1]['content']=before.replace(orig,demos(new)).replace(anchor,'Previous SQL: '+prior+'\n\nCurrent question: ')
   if a[-1]=='3':msgs[0]['content']+=suffix
   budget=min(4000,16384-128-len(tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,enable_thinking=req['think'])))
   body=dict(model='Qwen3-8B',messages=msgs,temperature=0,top_p=1,max_tokens=budget,chat_template_kwargs=dict(enable_thinking=req['think']))
   jobs.append((a,key,ds,r['db'],item,prior,body))
 def generate(j):
  a,key,dataset,db,item,prior,body=j
  port=8018 if a.startswith('on') else 8017
  p=H/f'roll{n}_{dataset}_{a}_{key}.json'
  if not p.exists():
   req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=900) as res:v=json.load(res)
   p.write_text(json.dumps(dict(body=body,result=v)))
  v=read(p);assert v['body']==body
  raw=_extract_sql(_THINK.sub('',v['result']['choices'][0]['message']['content'] or '').strip())
  sql=structured_postprocess('SQL: '+raw,Path('data')/dataset/'database'/db/(db+'.sqlite'))
  print(dataset,a,key,item['sql']!=sql,flush=True)
  item.update(sql=sql,previous=prior)
 with concurrent.futures.ThreadPoolExecutor(12) as pool:list(pool.map(generate,jobs))
 (H/f'calls{n}_{ds}.json').write_text(json.dumps(calls))
 jobs=[]
(H/f'ready{n}').touch()
