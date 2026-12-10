"""2x2 factorial with paired first outputs and independent full predicted histories."""
import copy,hashlib,json,sys,threading,time,types
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
H=Path(__file__).resolve().parent;R=H.parents[2]
G=types.ModuleType('e385_transport');G.__file__=str(H/'engine.py');sys.modules[G.__name__]=G
exec(compile((H.parent/'e384_first_scope/generate.py').read_text(),str(H/'engine.py'),'exec'),G.__dict__)
sys.path.insert(0,str(H.parent/'e385_grounded_state'))
from grounding import snapshot,render
sys.path.insert(0,str(H.parent/'e386_state_causality'))
from variants import render_variant
from decision import PROMPT,catalog,parse,compile_note,observation
MODES=['role_replay','role_only','role_contract']
REFERENCE={x['did']:x for x in map(json.loads,(H.parent/'e386_state_causality/dialogs_sparc.jsonl').read_text().splitlines())}
P=H.parent/'e379_first_joint'
BANK={x['case_id']:x for x in map(json.loads,(P/'bank_first.jsonl').read_text().splitlines())}
OLD={x['did']:x for x in map(json.loads,(P/'dialogs_sparc.jsonl').read_text().splitlines())}
class Client(G.Client):
 def __init__(self,client,tok,did):
  super().__init__(client,tok,did,{},{});self.cache={};self.previous_state=None;self.tid=0;self.case=None
  for t in OLD[did]['turns']:
   for mode in ['p6_control','p6_first']:
    a=t['arms'][mode]
    for r in a['requests']:
     k=r['prompt_sha256'];v=(a['response'],'e379_'+mode)
     if k in self.cache:assert self.cache[k][0]==v[0]
     self.cache[k]=v
  for t in REFERENCE[did]['turns']:
   a=t['arms']['role_links']
   for r in a['requests']:self.cache[r['prompt_sha256']]=(a['response'],'e386_role_links')
 def chat(self,messages,max_tokens=4000,**kwargs):
  messages=copy.deepcopy(messages)
  if self.tid==0 and True:
   c=self.case;messages[-1]['content']+='\nAdditional example from a DIFFERENT database. Use its question-to-schema mapping only when relevant; do not copy identifiers or literal values to the current database.\n'+json.dumps(dict(schema=c['schema'],question=c['q'],sql=c['gold']),ensure_ascii=False)+'\n'
  if self.tid>0 and True:
   assert self.previous_state is not None;messages[-1]['content']+=render_variant(self.previous_state,'role_links',R/f'data/sparc/database/{OLD[self.did]["db"]}/{OLD[self.did]["db"]}.sqlite')
  if self.tid>0 and self.mode!='role_replay':
   choices=catalog(self.previous_state,R/f'data/sparc/database/{OLD[self.did]["db"]}/{OLD[self.did]["db"]}.sqlite')
   if choices['roles']:
    payload=dict(schema=self.schema,user_questions=[dict(turn=i,text=q) for i,q in enumerate(self.questions)],current_turn=self.tid,previous_submitted_sql=self.previous_sql,choices=choices)
    pm=[dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(payload,ensure_ascii=False,sort_keys=True))]
    nplan=len(self.tokenizer.apply_chat_template(pm,tokenize=True,add_generation_prompt=True,enable_thinking=False));bp=min(1600,16384-nplan-128)
    pk=G.request_key(pm,bp,{'think':False})
    if pk in self.cache:
     raw,origin=self.cache[pk];self.counts['shared_calls']+=1;self.last.append(dict(stage='plan',prompt_sha256=pk,prompt_tokens=nplan,max_tokens=bp,shared_from=origin))
    else:
     raw=self.call(pm,1600,{'think':False},'plan');self.cache[pk]=(raw,self.mode)
    plan,errors=parse(raw,choices,self.questions)
    self.plan_record=dict(triggered=True,raw=raw,accepted=bool(plan['roles']) and not errors,errors=errors,plan=plan,choices=choices)
    self.counts['role_plans']+=1;self.counts['role_plan_accepted' if self.plan_record['accepted'] else 'role_plan_abstained']+=1
    if self.plan_record['accepted']:messages[-1]['content']+=compile_note(plan,choices,self.mode=='role_contract')
  n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)));budget=min(max_tokens,16384-n-128)
  if budget<512:raise RuntimeError('Context exhausted; no truncation')
  key=G.request_key(messages,budget,kwargs)
  if key in self.cache:
   out,source=self.cache[key];self.counts['shared_calls']+=1;self.last.append(dict(stage='sql',prompt_sha256=key,prompt_tokens=n,max_tokens=budget,shared_from=source,first_example_id=self.case['case_id'] if self.tid==0 and True else None));return out
  if self.mode=='role_replay':raise RuntimeError('Replay prompt mismatch; do not resample')
  out=self.call(messages,max_tokens,kwargs,'sql');self.cache[key]=(out,self.mode);self.last[-1]['first_example_id']=self.case['case_id'] if self.tid==0 and True else None;return out

def setup():
 cfg=G.RunConfig.from_yaml(str(H/'cfg_sparc.yaml'));G.TR._DROP=set(json.loads((R/cfg.demo_drop).read_text()))
 review=json.loads((P/'first_resource_review.json').read_text());assert review['approved_for_trial']
 for name,digest in review['files'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest
 raw=G.load_dialogues('sparc','train');ids=json.loads((R/cfg.dialog_ids).read_text());assert len(ids)==420
 dialogs=[dict(database_id=raw[i]['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in raw[i]['interaction']]) for i in ids];assert sum(len(d['interaction']) for d in dialogs)==1233
 tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True);p=G.make_prompter(cfg);return cfg,dialogs,tok,p

def run_one(i,d,cfg,tok,p,client=None):
 did=str(i);db=d['database_id'];G.TR._TLS.exclude_db=db;G.TR._TLS.partition=None;G.TR._TLS.excl=None
 if client is None:
  client=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+i%2}/v1','EMPTY',retries=1,backoff=0,think=True);client._client=client._client.with_options(max_retries=0,timeout=300)
 paired=Client(client,tok,did);case_id=OLD[did]['turns'][0]['arms']['p6_first']['requests'][0]['first_example_id'];paired.case=BANK[case_id];paired.schema=p._pm.get_db_prompt(p._args,db);assert paired.case['db']!=db and OLD[did]['db']==db
 states={m:G.DialogueState(dialog_id=did,db_id=db) for m in MODES};turns=[]
 for j,t in enumerate(d['interaction']):
  paired.tid=j;paired.questions=[q['utterance'] for q in d['interaction'][:j+1]];arms={}
  for mode in MODES:
   paired.mode=mode;paired.last=[];paired.plan_record=dict(triggered=False);paired.previous_sql=states[mode].commits[-1].pred_sql if j else None;paired.previous_state=turns[-1]['arms'][mode]['grounded_state'] if j else None
   trace=G._run_turn(cfg,paired,p,states[mode],i,d,j);trace.pop('gold',None);assert trace['response'].strip() and trace['question']==t['utterance']
   committed=states[mode].commits[-1].pred_sql
   facts=snapshot(committed,R/f'data/sparc/database/{db}/{db}.sqlite',[x['utterance'] for x in d['interaction'][:j+1]])
   trace.update(role_decision=copy.deepcopy(paired.plan_record),role_observation=observation(paired.plan_record['plan'],paired.plan_record['choices'],facts) if paired.plan_record.get('accepted') else [],requests=copy.deepcopy(paired.last),history_carried=states[mode].commits[-1].carried_text,committed_sql=committed,grounded_state=facts,read_state_sha256=paired.previous_state['sql_sha256'] if j and True else None);arms[mode]=trace
  if j==0:
   for a,b in [('role_replay',m) for m in MODES[1:]]:assert arms[a]['response']==arms[b]['response'] and arms[a]['committed_sql']==arms[b]['committed_sql']
  expected=REFERENCE[did]['turns'][j]['arms']['role_links'];assert arms['role_replay']['response']==expected['response'] and arms['role_replay']['committed_sql']==expected['committed_sql']
  turns.append(dict(tid=j,arms=arms))
 return dict(did=did,db=db,turns=turns,request_counts=dict(paired.counts))

def main():
 cfg,dialogs,tok,p=setup();path=H/'dialogs_sparc.jsonl';done={};counts=Counter();lock=threading.Lock();start=time.monotonic()
 if path.exists():
  for line in path.read_text().splitlines():
   x=json.loads(line);assert x['did'] not in done and len(x['turns'])==len(dialogs[int(x['did'])]['interaction']);done[x['did']]=x;counts.update(x['request_counts'])
 def status(state='generating',**kw):G.write('status_sparc.json',dict(state=state,total_dialogues=420,complete_dialogues=len(done),completed_chain_turns=len(MODES)*sum(len(x['turns']) for x in done.values()),elapsed_seconds=time.monotonic()-start,counts=dict(counts),empty_sql={m:sum(not t['arms'][m]['committed_sql'] for d in done.values() for t in d['turns']) for m in MODES},**kw))
 def one(i,d):
  x=run_one(i,d,cfg,tok,p)
  with lock:
   with path.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
   done[str(i)]=x;counts.update(x['request_counts']);status()
  print('COMPLETE',i,flush=True)
 status();failures=[]
 with ThreadPoolExecutor(8) as a,ThreadPoolExecutor(8) as b:
  fs={(a if i%2==0 else b).submit(one,i,d):i for i,d in enumerate(dialogs) if str(i) not in done}
  for f in as_completed(fs):
   try:f.result()
   except Exception as exc:failures.append(dict(did=fs[f],error=repr(exc)));print('FAILED',fs[f],repr(exc),flush=True)
 if set(done)!=set(map(str,range(420))):status('failed',failures=failures);raise RuntimeError('Incomplete; no score')
 status('complete',failures=failures)
if __name__=='__main__':main()
