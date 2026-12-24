import sys,json,random,urllib.request,time,concurrent.futures,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
OLD=H.parent/'e548b_public_context'
def read(p):return json.loads(p.read_text())
def main(gpu):
 url=f'http://127.0.0.1:{8017+gpu}/v1'
 for _ in range(240):
  try:
   if json.load(urllib.request.urlopen(url+'/models',timeout=3))['data'][0]['id']=='Qwen3-8B':break
  except OSError:time.sleep(3)
 else:raise TimeoutError()
 jobs=[]
 for ds in ('sparc','cosql'):
  for k,c in read(OLD/f'calls3_{ds}.json').items():
   jobs.append((ds,k,c['witness']['request']))
 assert len(jobs)==150
 for trial in range(4):
  arm=('on' if gpu else 'off')+str(trial)
  root=H/arm
  root.mkdir(exist_ok=True)
  batch=jobs.copy()
  random.Random(561+trial%3).shuffle(batch)
  def call(job):
   ds,k,key=job
   item=read(H/f'{ds}_{key}.json')
   messages=item['messages']
   if trial==3:
    messages[0]['content']+=' Before inspecting alternatives, privately reconstruct the complete current request from the dialogue. Identify what the user asks to return and which earlier conditions still apply. Then test your interpretation against the observations. Revise it only for a discrepancy grounded in the user’s words. Preserve the required output format.'
   data=json.dumps(dict(model='Qwen3-8B',messages=messages,temperature=0,top_p=1,max_tokens=item['budget'],chat_template_kwargs=dict(enable_thinking=item['think']))).encode()
   path=root/f'{ds}_{k}.json'
   digest=hashlib.sha256(data).hexdigest()
   if path.exists():
    assert read(path)['digest']==digest
    return
   req=urllib.request.Request(url+'/chat/completions',data,{'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=900) as resp:raw=json.load(resp)
   choice=raw['choices'][0]
   path.write_text(json.dumps(dict(digest=digest,text=choice['message']['content'],finish=choice['finish_reason'],usage=raw['usage'])))
  t=time.monotonic()
  with concurrent.futures.ThreadPoolExecutor(48) as pool:list(pool.map(call,batch))
  print(arm,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
