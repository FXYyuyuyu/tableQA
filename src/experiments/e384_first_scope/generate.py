"""Complete first-turn screen; fixed P6 decoder, no gold or pool in prompts."""
import copy,hashlib,json,os,re,sys,threading,time
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(E364_TRANSPORT_LOG=str(H),NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost',TOKENIZERS_PARALLELISM='false',MTSQL_PARSER_POLICY='fk',MTSQL_VALUE_SNAP_POLICY='scoped')
sys.path[:0]=[str(R/'src'),str(H.parent/'e364_semantic_beam')]
from stream_transport import StreamingClient
from mtsql.config import RunConfig
from mtsql.data.loader import load_dialogues
from mtsql.gen.prompt import make_prompter
from mtsql.pipeline.runner import _run_turn
from mtsql.state.dialogue import DialogueState
from mtsql.planning import transition as TR
from transformers import AutoTokenizer
MODES=['p6_control','rewrite','scope']
COMMON='Interpret the database question using only its wording and the supplied schema. Do not write SQL. Do not invent restrictions or resolve ambiguity by inventing requested fields. Return compact plain text, not JSON or XML.'
PLAN={
 'rewrite':COMMON+' Rewrite the question as one self-contained question, preserving its requested information and qualifications. Retain genuine ambiguity explicitly rather than guessing.',
 'scope':COMMON+''' Describe only these three parts of the question's scope:
SUBJECT: which objects or population the question concerns; do not enumerate output columns.
QUALIFICATIONS: which related objects must exist, must not exist, or must satisfy a joint requirement; name relevant schema relations where supported.
RESTRICTIONS: required conditions and their scope, including quantifiers, negation and extrema when stated.
For each nonempty requirement cite the supporting words. Write none for an absent requirement and unresolved for an uncertain mapping. Do not pick projection columns or a SQL template. Distinguish the population being measured from rows merely qualifying it. This is a fallible draft for the SQL writer to check.'''}

def write(name,value):
 p=H/(name+'.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');p.replace(H/name)
def request_key(messages,budget,kwargs):return hashlib.sha256(json.dumps([messages,budget,kwargs],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
class Client:
 def __init__(self,client,tok,did,seed,expected):
  self.client=client;self.tokenizer=tok;self.did=did;self.mode=None;self.plan_text=None;self.last=[];self.counts=Counter();self.seed=seed;self.expected=expected
 def call(self,messages,max_tokens,kwargs,stage):
  n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)));budget=min(max_tokens,16384-n-128)
  if budget<512:raise RuntimeError('Context exhausted')
  key=request_key(messages,budget,kwargs);meta=dict(stage=stage,prompt_sha256=key,prompt_tokens=n,max_tokens=budget)
  if self.mode=='p6_control':
   assert key in self.seed,('P6 prompt mismatch',self.did,key)
   self.counts['shared_calls']+=1;self.last.append(dict(meta,shared_from='e379_p6_control'));return self.seed[key]
  errors=[]
  for attempt in range(2):
   self.counts['attempted_calls']+=1
   try:
    out=self.client.chat(messages,max_tokens=budget,**kwargs)
    if not out.strip():raise RuntimeError('Empty model response')
    self.counts['successful_calls']+=1;break
   except Exception as exc:errors.append(repr(exc))
  else:raise RuntimeError(str(errors))
  fallback=False
  if stage=='sql' and (('<think>' in out and '</think>' not in out) or not re.search(r'\b(?:SELECT|WITH)\b',out.split('</think>')[-1],re.I)):
   self.counts['attempted_calls']+=1;out=self.client.chat(messages,max_tokens=budget,**dict(kwargs,think=False))
   if not out.strip():raise RuntimeError('Empty SQL fallback')
   self.counts['successful_calls']+=1;self.counts['direct_fallbacks']+=1;fallback=True
  self.last.append(dict(meta,shared_from=None,attempt_errors=errors,direct_fallback=fallback));return out
 def chat(self,messages,max_tokens=4000,**kwargs):
  messages=copy.deepcopy(messages)
  if self.plan_text is not None:messages[-1]['content']+='\n\nFallible interpretation draft (check every claim against the original question and schema; correct it if needed):\n'+self.plan_text+'\nKeep the original required response format.'
  return self.call(messages,max_tokens,kwargs,'sql')

def main():
 cfg=RunConfig.from_yaml(str(H/'cfg_sparc.yaml'));TR._DROP=set(json.loads((R/cfg.demo_drop).read_text()))
 raw=load_dialogues('sparc','train');ids=json.loads((R/cfg.dialog_ids).read_text());assert len(ids)==420
 dialogs=[dict(database_id=raw[i]['database_id'],interaction=[dict(utterance=raw[i]['interaction'][0]['utterance'],query='')]) for i in ids]
 old={x['did']:x for x in map(json.loads,(H.parent/'e379_first_joint/dialogs_sparc.jsonl').read_text().splitlines())};assert set(old)==set(map(str,range(420)))
 tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True);prompter=make_prompter(cfg)
 path=H/'dialogs_sparc.jsonl';done={};counts=Counter();started=time.monotonic();lock=threading.Lock()
 if path.exists():
  for line in path.read_text().splitlines():
   x=json.loads(line);did=x['did'];assert did not in done and len(x['turns'])==1 and set(x['turns'][0]['arms'])==set(MODES);done[did]=x;counts.update(x['request_counts'])
 def status(state='generating',**extra):
  write('status_sparc.json',dict(state=state,total_dialogues=420,complete_dialogues=len(done),completed_chain_turns=3*len(done),elapsed_seconds=round(time.monotonic()-started,1),counts=dict(counts),empty_sql={m:sum(not d['turns'][0]['arms'][m]['pred_sql'] for d in done.values()) for m in MODES},**extra))
 def one(i,d):
  did=str(i);db=d['database_id'];q=d['interaction'][0]['utterance'];TR._TLS.exclude_db=db;TR._TLS.partition=None;TR._TLS.excl=None
  prev=old[did]['turns'][0]['arms']['p6_control'];seed={r['prompt_sha256']:prev['response'] for r in prev['requests']}
  port=8017+i%2;client=StreamingClient('Qwen3-8B',f'http://127.0.0.1:{port}/v1','EMPTY',retries=1,backoff=0,think=True);client._client=client._client.with_options(max_retries=0,timeout=300)
  paired=Client(client,tok,did,seed,prev);arms={}
  for mode in MODES:
   paired.mode=mode;paired.last=[];paired.plan_text=None
   if mode!='p6_control':
    messages=[dict(role='system',content=PLAN[mode]),dict(role='user',content='Database schema:\n'+prompter._pm.get_db_prompt(prompter._args,db)+'\n\nQuestion: '+q)]
    paired.plan_text=paired.call(messages,1600,{'think':False},'plan').split('</think>')[-1].strip()
    if not paired.plan_text:raise RuntimeError('Empty plan after envelope')
   state=DialogueState(dialog_id=did,db_id=db);trace=_run_turn(cfg,paired,prompter,state,i,d,0);trace.pop('gold',None)
   assert trace['response'].strip() and trace['db_id']==db and trace['question']==q
   if mode=='p6_control':assert trace['response']==prev['response']
   trace.update(requests=copy.deepcopy(paired.last),plan=paired.plan_text,history_carried=state.commits[-1].carried_text,committed_sql=state.commits[-1].pred_sql);arms[mode]=trace
  x=dict(did=did,db=db,turns=[dict(tid=0,arms=arms)],request_counts=dict(paired.counts))
  with lock:
   with path.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
   done[did]=x;counts.update(paired.counts);status()
  print('COMPLETE',i,flush=True)
 status();failures=[]
 # Two fixed eight-worker queues ensure per-device concurrency never exceeds eight.
 with ThreadPoolExecutor(8) as a,ThreadPoolExecutor(8) as b:
  fs={(a if i%2==0 else b).submit(one,i,d):i for i,d in enumerate(dialogs) if str(i) not in done}
  for f in as_completed(fs):
   try:f.result()
   except Exception as exc:failures.append(dict(did=fs[f],error=repr(exc)));print('FAILED',fs[f],repr(exc),flush=True)
 if set(done)!=set(map(str,range(420))):status('failed',failures=failures);raise RuntimeError('Incomplete generation: no full score')
 status('complete',failures=failures)
if __name__=='__main__':main()
