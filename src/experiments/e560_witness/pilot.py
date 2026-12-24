"""Frozen-prefix Qwen3-8B pilot. Labels never enter prompts."""
import hashlib,json,re,urllib.request,concurrent.futures
from pathlib import Path
H=Path(__file__).resolve().parent
def run(job):
 r,show=job
 key=f"{r['ds']}-{r['i']}"
 swap=int(hashlib.sha256(key.encode()).hexdigest(),16)%2
 prompt="""Resolve a conversational SQLite query. Both candidates produced the same answer on the original database. Decide which behavior matches the latest request in context. The previous submission can be wrong. Prefer neither verbosity nor brevity. If the difference is irrelevant, both are flawed or intent is unclear, abstain.
Write one self-contained question, then one short reason tied to the user's words. End with a line DECISION: A or DECISION: B or DECISION: UNKNOWN.
"""
 prompt+='Dialogue in order: '+json.dumps(r['questions'])+'\nPrevious submission: '+r['prev']
 if show:prompt+='\nHypothetical stress test on synthetic data, not evidence of user intent. Each observation gives total rows and up to two excess rows with multiplicity relative to the other option. This test ignores DISTINCT and column order.'
 for idx,name in enumerate('AB'):
  i=idx^swap
  prompt+='\n'+name+' SQL: '+r['ab'[i]]
  if show:prompt+='\n'+name+' observation: '+json.dumps(r[['left','right'][i]])[:700]
 body=json.dumps(dict(model='Qwen3-8B',messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False))).encode()
 path=H/'calls'/f'{key}-{show}.json'
 digest=hashlib.sha256(body).hexdigest()
 if path.exists():
  assert json.loads(path.read_text())['hash']==digest
  return
 req=urllib.request.Request('http://127.0.0.1:8017/v1/chat/completions',body,{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=240) as res:v=json.load(res)
 answer=v['choices'][0]['message']['content']
 dec=re.search(r'DECISION:\s*(A|B|UNKNOWN)[. ]*$',answer.strip())
 label=dec[1] if dec else 'INVALID'
 path.write_text(json.dumps(dict(hash=digest,prompt=prompt,answer=answer,decision=label,switch=label=='AB'[1-swap],usage=v['usage']),indent=1))
if __name__=='__main__':
 (H/'calls').mkdir(exist_ok=True)
 jobs=[(r,s) for r in json.loads((H/'frozen.json').read_text()) if r['k']=='8' and r['pairs'] for s in [0,1]]
 with concurrent.futures.ThreadPoolExecutor(16) as pool:list(pool.map(run,jobs))
 print(len(jobs))
