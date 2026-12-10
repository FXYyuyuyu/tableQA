"""Reuse the audited dialogue runner; change only the registered resource arms."""
import copy,hashlib,json,os,sys,threading,types
import yaml
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gate import schema_grounded
H=Path(os.environ.get('GROUNDED_EXPERIMENT_DIR',str(Path(__file__).resolve().parent)));R=H.parents[2];P=R/'src/experiments/e370_clause_contrast'
os.environ['REFLECTION_EXPERIMENT_DIR']=str(H)
M=types.ModuleType('grounded_engine');M.__file__=str(H/'engine.py');sys.modules[M.__name__]=M
source=(P/'generate.py').read_text().replace("MODES=['pool_plain','positive_only','single_contrast','pool_contrast']","MODES=['legacy_single','relevant_single','grounded_single','grounded_pool_hidden']").replace('ThreadPoolExecutor(8)','ThreadPoolExecutor(16)')
exec(compile(source,str(P/'generate.py'),'exec'),M.__dict__)
MODES=M.MODES;BaseClient=M.ArmClient;gate=json.loads((H/'relevance_cache.json').read_text());grounded=list(map(json.loads,(H/'bank_grounded.jsonl').read_text().splitlines()));manifest=json.loads((H/'bank_manifest.json').read_text());assert hashlib.sha256((H/'bank_grounded.jsonl').read_bytes()).hexdigest()==manifest['grounded_bank_sha256']
DATASET=sys.argv[1];SPLIT=yaml.safe_load((H/f'cfg_{DATASET}.yaml').read_text())['split'];seeds={};legacy={}
for d in (map(json.loads,(P/f'dialogs_{DATASET}.jsonl').read_text().splitlines()) if SPLIT=='train' else []):
 seeds[d['did']]={request['prompt_sha256']:(tr['response'],'e370:'+a) for t in d['turns'] for a,tr in t['arms'].items() for request in tr['requests']};legacy[d['did']]={t['tid']:t['arms']['single_contrast']['response'] for t in d['turns']}
clients=[M.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{p}/v1','EMPTY',retries=1,backoff=0,think=True) for p in [8017,8018]]
for c in clients:c._client=c._client.with_options(max_retries=0,timeout=300)
semaphores=[threading.Semaphore(8),threading.Semaphore(8)];assign_lock=threading.Lock();assign=0
POOL_NOTE='\nUnverified proposals for the CURRENT question from seven system configurations. They can share a mistake. Resolve the question from its language and schema; keep a correct proposal or produce a better SQL. Agreement alone is not evidence. Return one normal final SQL, not two interpretations.\n'

class Client(BaseClient):
 def __init__(self,client,tokenizer,teacher,banks):
  global assign
  super().__init__(client,tokenizer,teacher,banks)
  with assign_lock:self.port=assign%2;assign+=1
  self.client=clients[self.port];self.seeded=False
 def chat(self,messages,max_tokens=6000,**kwargs):
  if not self.seeded:self.cache.update(seeds.get(self.did,{}));self.seeded=True
  target=self.teacher[(self.did,self.tid)];messages=copy.deepcopy(messages);entry=M.retrieve(self.banks['single_contrast'],target['db'],self.previous,target['q'],target['sqls']);cid=entry['case_id'] if entry else None;gate_value=None
  if entry and self.mode!='legacy_single':
   key=hashlib.sha256(json.dumps([DATASET,self.did,self.tid]).encode()).hexdigest()[:16];g=gate[key];p=g['payload'];assert p['source_case_id']==cid and p['target_db']==target['db'] and p['target_question']==target['q'] and p['target_previous_questions']==self.previous
   lab=g['label'];gate_value='unknown' if lab.get('error') else lab['review']['relevance']
   if lab.get('error') or gate_value!='applicable' or not schema_grounded(lab,target['db']):entry=None
  extra='' if self.mode=='grounded_pool_hidden' else POOL_NOTE+json.dumps([dict(id=f'P{k}',sql=s) for k,s in enumerate(target['sqls'])],ensure_ascii=False)+'\n'
  if entry:
   example=next(x for x in grounded if x['case_id']==entry['case_id']) if self.mode in ['grounded_single','grounded_pool_hidden'] else entry
   extra+=M.lesson_block(example)
  messages[-1]['content']+=extra;n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=True));budget=min(max_tokens,16384-n-128)
  if budget<512:raise M.InfrastructureFailure('Context reserve violated; no truncated evidence')
  key=hashlib.sha256(json.dumps([messages,budget,kwargs],ensure_ascii=False,sort_keys=True).encode()).hexdigest();meta=dict(prompt_sha256=key,resource_case=entry['case_id'] if entry else None,retrieved_case=cid,relevance_gate=gate_value,prompt_tokens=n,max_tokens=budget)
  if key in self.cache:
   response,origin=self.cache[key];self.counts['seeded_calls' if origin.startswith('e370:') else 'shared_calls']+=1;self.last.append(dict(meta,shared_from=origin))
   if self.mode=='legacy_single' and SPLIT=='train':assert response==legacy[self.did][self.tid],'Legacy response not byte-identical'
   return response
  if self.mode=='legacy_single' and SPLIT=='train':raise M.InfrastructureFailure('Legacy prompt does not match frozen e370 seed '+key)
  errors=[];response=''
  for _ in range(2):
   self.counts['attempted_calls']+=1
   try:
    with semaphores[self.port]:response=self.client.chat(messages,max_tokens=budget,**kwargs)
    if not response.strip():raise ValueError('Empty model response')
    self.counts['successful_calls']+=1;break
   except Exception as exc:errors.append(repr(exc))
  if not response.strip():raise M.InfrastructureFailure(str(errors))
  fallback=False;final=response.split('</think>')[-1]
  if ('<think>' in response and '</think>' not in response) or not M.re.search(r'\b(?:SELECT|WITH)\b',final,M.re.I):
   self.counts['attempted_calls']+=1
   with semaphores[self.port]:response=self.client.chat(messages,max_tokens=budget,think=False)
   if not response.strip():raise M.InfrastructureFailure('Empty fallback')
   self.counts['successful_calls']+=1;self.counts['direct_fallbacks']+=1;fallback=True
  self.cache[key]=(response,self.mode);self.last.append(dict(meta,shared_from=None,direct_fallback=fallback,attempt_errors=errors));return response
M.ArmClient=Client
if __name__=='__main__':M.main()
