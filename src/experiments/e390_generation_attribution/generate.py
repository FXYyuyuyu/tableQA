import copy,importlib.util,json,os,sys,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
H=Path(__file__).resolve().parent;R=H.parents[2]
sp=importlib.util.spec_from_file_location('frozen_p6',H.parent/'e389_sparc_dev_confirmation/generate.py');G=importlib.util.module_from_spec(sp);sys.modules[sp.name]=G;sp.loader.exec_module(G)
sys.path.insert(0,str(H));from compiler import compile_ir
import stream_transport
stream_transport.H=H
MODES=['p6_a','p6_b','set_ir','rows_ir']
CONTRACT='''\nFor this run replace the required response format with one JSON object containing exactly two string fields: population_sql and answer_sql. Do not return SELF-CONTAINED or SQL tags or prose. Both values must be complete SQLite SELECT queries. population_sql queries the actual schema. answer_sql may refer ONLY to the table answer_population, which the compiler will define as population_sql. Give population columns explicit stable aliases when needed by answer_sql. The program compiles WITH answer_population AS (population_sql) answer_sql, so all required filtering and bindings must be implemented in these queries. Do not invent constraints or values. Preserve the question's output fields, duplicate semantics, counting object, negation and extrema; use UNION/EXCEPT or subqueries when warranted. Do not add extra output fields merely to explain the answer.\n'''
STRATEGY={
'set_ir':'''Build the answer population first: objects satisfying all stated qualifications, using membership/anti-membership where appropriate to prevent a qualifying relationship from accidentally multiplying answer objects. Do not deduplicate when the question asks for relationship rows or duplicates. Include the actual attributes needed by the answer. Then answer_sql projects, aggregates or orders that population. Distinguish what qualifies an object from what is counted or returned.''',
'rows_ir':'''Build the required relationship rows first: explicitly bind all required schema relationships and role-specific join keys, and preserve the row grain needed for the question. population_sql should expose required attributes under explicit aliases. answer_sql then computes the requested projection, grouping, aggregation and extrema over those rows. Do not introduce joins merely because they exist in the schema, or count relationship rows when entities were requested.'''}
class Client(G.Client):
 def chat(self,messages,max_tokens=4000,**kwargs):
  messages=copy.deepcopy(messages);c=self.case
  messages[-1]['content']+='\nAdditional example from a DIFFERENT database. Use its question-to-schema mapping only when relevant; do not copy identifiers or literal values to the current database.\n'+json.dumps(dict(schema=c['schema'],question=c['q'],sql=c['gold']),ensure_ascii=False)+'\n'
  if self.mode in STRATEGY:messages[-1]['content']+=CONTRACT+STRATEGY[self.mode]
  raw=self.call(messages,4000,kwargs,'sql');self.raw=raw;self.ir=None;self.compile_error=None
  if self.mode in STRATEGY:
   try:sql,self.ir=compile_ir(raw)
   except Exception as exc:self.compile_error=repr(exc);return 'SELF-CONTAINED: '+self.question+'\nSQL: '
   return 'SELF-CONTAINED: '+self.question+'\nSQL: '+sql
  return raw

def main():
 cfg,_,tok,p=G.setup();cfg.split='train';items=list(map(json.loads,(H/'panel_inputs.jsonl').read_text().splitlines()));assert len(items)==76
 old={x['did']:x for x in map(json.loads,(H.parent/'e386_state_causality/dialogs_sparc.jsonl').read_text().splitlines())}
 path=H/'panel_outputs.jsonl';done={x['did']:x for x in map(json.loads,path.read_text().splitlines())} if path.exists() else {};lock=threading.Lock()
 def one(item):
  did=item['did'];i=int(did);db=item['db'];G.G.TR._TLS.exclude_db=db;G.G.TR._TLS.partition=None;G.G.TR._TLS.excl=None
  client=G.G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+i%2}/v1','EMPTY',retries=1,backoff=0,think=True);client._client=client._client.with_options(max_retries=0,timeout=300)
  c=Client(client,tok,did);c.case=G.BANK[old[did]['turns'][0]['arms']['role_links']['requests'][0]['first_example_id']];assert c.case['db']!=db
  arms={};d=dict(database_id=db,interaction=[dict(utterance=item['question'],query='')])
  for mode in MODES:
   c.mode=mode;c.tid=0;c.question=item['question'];c.last=[];state=G.G.DialogueState(dialog_id=did,db_id=db)
   tr=G.G._run_turn(cfg,c,p,state,i,d,0);tr.pop('gold',None)
   if c.compile_error:assert not tr['pred_sql'],'invalid compiler must not produce SQL'
   arms[mode]=dict(sql=tr['pred_sql'],response=tr['response'],raw=c.raw,ir=c.ir,compile_error=c.compile_error,requests=c.last)
  out=dict(**item,arms=arms,counts=dict(c.counts))
  with lock:
   with path.open('a') as f:f.write(json.dumps(out,ensure_ascii=False)+'\n')
   done[did]=out;(H/'generation_status.json').write_text(json.dumps(dict(state='generating',complete=len(done),total=76)))
  print('DONE',did,flush=True)
 with ThreadPoolExecutor(8) as a,ThreadPoolExecutor(8) as b:
  futures=[(a if int(x['did'])%2==0 else b).submit(one,x) for x in items if x['did'] not in done]
  for f in as_completed(futures):f.result()
 assert len(done)==76
 (H/'generation_status.json').write_text(json.dumps(dict(state='complete',complete=76,total=76)))
if __name__=='__main__':main()
