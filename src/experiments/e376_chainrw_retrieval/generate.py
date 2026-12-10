"""Actual own-history chainrw, paired lexical/semantic retrieval; no pool prompts."""
import copy,hashlib,inspect,json,os,re,sys,threading,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ['REFLECTION_EXPERIMENT_DIR']=str(H)
P=R/'src/experiments/e370_clause_contrast/generate.py'
M=types.ModuleType('chainrw_engine');M.__file__=str(H/'engine.py');sys.modules[M.__name__]=M
s=P.read_text().replace("MODES=['pool_plain','positive_only','single_contrast','pool_contrast']","MODES=['lex_control','semantic_rw']").replace('ThreadPoolExecutor(8)','ThreadPoolExecutor(16)')
s=s.replace('paired.mode=mode;paired.last=[];', 'paired.mode=mode;paired.last=[];TR._TLS.rw_mode=mode;TR._TLS.rw_demos=[];')
exec(compile(s,str(P),'exec'),M.__dict__)
import numpy as np
from sentence_transformers import SentenceTransformer
from mtsql.gen import paradigms as G
from mtsql.planning import transition as T
tls=T._TLS
resource=json.loads((H/'resource_audit.json').read_text())
for name,digest in resource['files'].items():assert hashlib.sha256((H/name).read_bytes()).hexdigest()==digest
bank=list(map(json.loads,(H/'bank_rw.jsonl').read_text().splitlines()));vectors=np.load(H/'bank_vectors.npy');assert len(bank)==len(vectors)
idx={r['source_row']:i for i,r in enumerate(bank)}
encoder=SentenceTransformer('/data/fxy/models/bge-base-en-v1.5',device='cpu',local_files_only=True)
embedding_lock=threading.Lock()

def retrieve(B,prev_sc,q,k):
 assert all(T.keep_db(r['db']) for r in B)
 if tls.rw_mode=='lex_control':
  key=G._toks(prev_sc+' '+q);top=sorted(B,key=lambda r:-len(key&r['_t'])/max(len(key|r['_t']),1))[:k]
 else:
  with embedding_lock:v=encoder.encode([prev_sc+' [SEP] '+q],normalize_embeddings=True,show_progress_bar=False)[0]
  scores=vectors@v;top=sorted(B,key=lambda r:(-float(scores[idx[r['source_row']]]),r['source_row']))[:k]
 tls.rw_demos=[dict(source_row=r['source_row'],db=r['db']) for r in top]
 return top

# Patch this experiment's process only; shared core remains byte-identical.
fn=inspect.getsource(G.chainrw)
old="top = sorted(B, key=lambda r: -len(key & r['_t']) / max(len(key | r['_t']), 1))[:k]"
assert fn.count(old)==1
G.__dict__['_e376_retrieve']=retrieve
exec(compile(fn.replace(old,'top = _e376_retrieve(B, prev_sc, q, k)'),str(H/'isolated_chainrw.py'),'exec'),G.__dict__)
G.MODES['chainrw']=G.chainrw
clients=[M.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{p}/v1','EMPTY',retries=1,backoff=0,think=True) for p in [8017,8018]]
for c in clients:c._client=c._client.with_options(max_retries=0,timeout=300)
locks=[threading.Semaphore(8),threading.Semaphore(8)];counter_lock=threading.Lock();counter=0

class Client(M.ArmClient):
 def __init__(self,*args):
  global counter
  super().__init__(*args)
  with counter_lock:self.port=counter%2;counter+=1
  self.client=clients[self.port]
 def chat(self,messages,max_tokens=4000,**kwargs):
  n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)))
  budget=min(max_tokens,16384-n-128)
  if budget<512:raise M.InfrastructureFailure('Context exhausted; do not silently truncate evidence')
  key=hashlib.sha256(json.dumps([messages,budget,kwargs],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
  meta=dict(prompt_sha256=key,prompt_tokens=n,max_tokens=budget,retrieved_sources=copy.deepcopy(tls.rw_demos))
  if key in self.cache:
   response,origin=self.cache[key];self.counts['shared_calls']+=1;self.last.append(dict(meta,shared_from=origin));return response
  errors=[];response=''
  for attempt in range(2):
   self.counts['attempted_calls']+=1
   try:
    with locks[self.port]:response=self.client.chat(messages,max_tokens=budget,**kwargs)
    if not response.strip():raise ValueError('Empty response')
    self.counts['successful_calls']+=1;break
   except Exception as e:errors.append(repr(e))
  if not response.strip():raise M.InfrastructureFailure(str(errors))
  fallback=False
  if ('<think>' in response and '</think>' not in response) or not re.search(r'\b(?:SELECT|WITH)\b',response.split('</think>')[-1],re.I):
   kw=dict(kwargs,think=False);self.counts['attempted_calls']+=1
   with locks[self.port]:response=self.client.chat(messages,max_tokens=budget,**kw)
   if not response.strip():raise M.InfrastructureFailure('Empty direct fallback')
   self.counts['successful_calls']+=1;self.counts['direct_fallbacks']+=1;fallback=True
  self.cache[key]=(response,self.mode);self.last.append(dict(meta,shared_from=None,attempt_errors=errors,direct_fallback=fallback));return response
M.ArmClient=Client
if __name__=='__main__':M.main()
