import json,hashlib,re,urllib.request,concurrent.futures
from pathlib import Path
H=Path(__file__).resolve().parent
def run(r):
 path=H/'calls'/f"{r['ds']}-{r['i']}-2.json"
 prompt="""Audit a conversational SQL answer. Keep the incumbent unless a verbatim phrase in the user dialogue specifically contradicts its behavior AND the alternative resolves that contradiction without losing another requirement. The two queries agree on the current database. Synthetic examples illustrate possible consequences only, ignoring DISTINCT and column order. Never infer intent from synthetic values or output size alone. A merely possible ambiguity, an unstated preference or a different SQL style is insufficient. The previous submission may be wrong.
Write the complete user request in one sentence. Give the exact controlling quote on one line as QUOTE: ... and a brief explanation. End with DECISION: CHANGE or DECISION: KEEP.
"""
 prompt+='Dialogue: '+json.dumps(r['questions'])+'\nPrevious submission: '+r['prev']
 for title,q,o in [('Incumbent','a','left'),('Alternative','b','right')]:
  prompt+='\n'+title+' SQL: '+r[q]+'\nSynthetic row count and excess rows with multiplicities: '+json.dumps(r[o])[:700]
 body=json.dumps(dict(model='Qwen3-8B',messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False))).encode()
 digest=hashlib.sha256(body).hexdigest()
 if path.exists():
  assert json.loads(path.read_text())['hash']==digest
  v=json.loads(path.read_text())
  ans=v['answer']
 else:
  req=urllib.request.Request('http://127.0.0.1:8017/v1/chat/completions',body,{'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=240) as res:v=json.load(res)
  ans=v['choices'][0]['message']['content']
 m=re.search(r'(?m)^[ *]*QUOTE:[ \t]*([^\n]+)',ans)
 quote=m[1].strip(' "\'“”‘’.*') if m else ''
 valid=len(quote.split())>=2 and any(quote.casefold() in q.casefold() for q in r['questions'])
 change=bool(re.search(r'DECISION:\s*CHANGE[. ]*$',ans.strip()))
 path.write_text(json.dumps(dict(hash=digest,prompt=prompt,answer=ans,quote=quote,change=change,switch=change and valid,usage=v['usage']),indent=1))
if __name__=='__main__':
 (H/'calls').mkdir(exist_ok=True)
 jobs=[r for r in json.loads((H/'frozen.json').read_text()) if r['k']=='8' and r['pairs']]
 with concurrent.futures.ThreadPoolExecutor(16) as pool:list(pool.map(run,jobs))
 print(len(jobs))
