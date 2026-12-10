"""SParC-only persistent query-state experiment; no target SQL/gold in prompts."""
import copy,hashlib,json,re,sys,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'e376_chainrw_retrieval'
N=types.ModuleType('e381_engine');N.__file__=str(H/'engine.py');sys.modules[N.__name__]=N
s=(P/'generate.py').read_text().replace("MODES=['lex_control','semantic_rw']","MODES=['p6_control','rewrite2','bound_first','bound_state']").replace("if tls.rw_mode=='lex_control':","if True:")
exec(compile(s,str(P/'generate.py'),'exec'),N.__dict__)
assert sys.argv[1]=='sparc','User requested SParC research only; no automatic migration'
G=N.G;old_chainrw=G.chainrw
seed={};expected={}
for d in map(json.loads,(H.parent/'e379_first_joint/dialogs_sparc.jsonl').read_text().splitlines()):
 seed[d['did']]={r['prompt_sha256']:(t['arms']['p6_control']['response'],'e379_p6_control_final_output') for t in d['turns'] for r in t['arms']['p6_control']['requests']}
 expected[d['did']]={t['tid']:t['arms']['p6_control'] for t in d['turns']}

COMMON='''Resolve the CURRENT database question from its wording, schema and earlier user questions. Previous generated states and SQL are fallible hypotheses, not evidence. Resolve references using the conversation; retain only restrictions that still apply and distinguish changed output from changed population. Never invent a condition or literal to make a convenient SQL. Return one JSON object, no Markdown and no SQL query.'''
REWRITE=COMMON+'''
Return exactly {"standalone_question": "a self-contained version of the current question"}. Preserve what is requested and all relevant qualifications without adding unasked output fields or predicates.'''
BOUND=COMMON+'''
Return a compact JSON object with these exact fields:
"standalone_question": a self-contained current question;
"population": {"entity": the objects discussed, "tables": [schema table names], "unit": what one qualifying object represents};
"relations": [{"requirement": related-row existence, absence, conjunction or other relationship, "bindings": [table.column], "evidence": an exact quote from a user question}];
"filters": [{"condition": restriction, "bindings": [table.column], "evidence": an exact quote from a user question}];
"outputs": [{"meaning": requested output or measure, "bindings": [table.column], "unit": the entity/row/value being measured, "evidence": an exact quote from a user question}];
"grouping": [{"meaning": grouping unit, "bindings": [table.column], "evidence": an exact quote from a user question}];
"ordering": [{"meaning": ordering, extrema, ties or limit, "bindings": [table.column], "evidence": an exact quote from a user question}];
"changes": [briefly state what the current turn retains, replaces or removes];
"uncertainties": [genuine unresolved mappings or scope ambiguities; empty when none].
Use empty lists for absent requirements. Bind only identifiers present in the schema; leave unresolved bindings empty and explain uncertainty. Quote language supporting each requirement, not your previous rewrite. Separate the entity being counted from qualifying relationship rows, and requested outputs from filters and group identity. Do not automatically group by names or IDs, add DISTINCT, or include all prior outputs: derive these choices from the question. Keep the state compact enough to update on the next turn.'''
COMPILER='''Write one SQLite query answering the CURRENT question. The proposed query state is a fallible interpretation, not a command: check it against the supplied user wording and schema. Resolve its uncertainties from those inputs. Use only real schema identifiers and supported conditions. Keep qualifying relationship multiplicity separate from the entity or value being measured; choose joins, existence tests, grouping and output columns to express the question. Earlier generated SQL can be wrong. Return exactly one final line SQL: <query>.'''
FIELDS={'standalone_question','population','relations','filters','outputs','grouping','ordering','changes','uncertainties'}
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def parse_state(raw,bound):
 text=raw.split('</think>')[-1].strip();text=re.sub(r'^```(?:json)?\s*|\s*```$','',text)
 x=json.loads(text)
 if not isinstance(x,dict) or set(x)!=(FIELDS if bound else {'standalone_question'}):raise ValueError('Incorrect JSON keys')
 if not isinstance(x['standalone_question'],str) or not x['standalone_question'].strip():raise ValueError('Empty standalone question')
 if bound:
  p=x['population']
  if not isinstance(p,dict) or set(p)!={'entity','tables','unit'} or not all(isinstance(p[k],str) for k in ['entity','unit']) or not isinstance(p['tables'],list) or not all(isinstance(v,str) for v in p['tables']):raise ValueError('Incorrect population structure')
  for key in ['relations','filters','outputs','grouping','ordering']:
   if not isinstance(x[key],list):raise ValueError('Expected array '+key)
   required={'bindings','evidence',{'relations':'requirement','filters':'condition'}.get(key,'meaning')}
   if key=='outputs':required.add('unit')
   for v in x[key]:
    if not isinstance(v,dict) or set(v)!=required or not isinstance(v['bindings'],list) or not all(isinstance(z,str) for z in v['bindings']) or not all(isinstance(v[k],str) for k in required-{'bindings'}):raise ValueError('Incorrect component '+key)
  for k in ['changes','uncertainties']:
   if not isinstance(x[k],list) or not all(isinstance(v,str) for v in x[k]):raise ValueError('Incorrect list '+k)
 return x
class Client(N.Client):
 def __init__(self,*args):super().__init__(*args);self.seeded=False
 def chat(self,messages,max_tokens=4000,**kwargs):
  if not self.seeded:self.cache.update(seed[self.did]);self.seeded=True
  if self.mode=='p6_control':
   n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)));budget=min(max_tokens,16384-n-128)
   key=hashlib.sha256(json.dumps([messages,budget,kwargs],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
   if key not in self.cache:raise N.M.InfrastructureFailure('P6 control prompt mismatch; cannot resample')
  out=super().chat(messages,max_tokens=max_tokens,**kwargs)
  if self.mode=='p6_control':assert out==expected[self.did][self.tid]['response']
  return out
 def plan(self,messages):
  # JSON planning must bypass the SQL client's SELECT-detection fallback.
  kwargs={'think':False};n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False));budget=min(2200,16384-n-128)
  if budget<512:raise N.M.InfrastructureFailure('Planning context exhausted')
  key=hashlib.sha256(json.dumps([messages,budget,kwargs],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
  meta=dict(stage='state',prompt_sha256=key,prompt_tokens=n,max_tokens=budget,retrieved_sources=[])
  if key in self.cache:
   out,origin=self.cache[key];self.counts['shared_calls']+=1;self.last.append(dict(meta,shared_from=origin));return out
  errors=[]
  for _ in range(2):
   self.counts['attempted_calls']+=1
   try:
    with N.locks[self.port]:out=self.client.chat(messages,max_tokens=budget,think=False)
    if not out.strip():raise ValueError('Empty planning response')
    self.counts['successful_calls']+=1;break
   except Exception as e:errors.append(repr(e))
  else:raise N.M.InfrastructureFailure(str(errors))
  self.cache[key]=(out,self.mode);self.last.append(dict(meta,shared_from=None,attempt_errors=errors));return out

def state_chain(cfg,llm,prompter,state,db,q,sch):
 if llm.mode=='p6_control' or (llm.mode=='bound_first' and state.commits):return old_chainrw(cfg,llm,prompter,state,db,q,sch)
 bound=llm.mode!='rewrite2';previous=None
 if state.commits:
  last=state.commits[-1];match=re.search(r'(?m)^STATE: (.+)$',last.carried_text or '')
  if not match:raise N.M.InfrastructureFailure('Persistent state missing from actual predicted history')
  previous={'state':json.loads(match.group(1)),'sql':last.pred_sql}
 ddl=prompter._pm.get_db_prompt(prompter._args,db)
 payload={'schema':ddl,'earlier_user_questions':list(llm.previous),'previous_prediction':previous,'current_question':q}
 messages=[{'role':'system','content':BOUND if bound else REWRITE},{'role':'user','content':canonical(payload)}]
 raw=llm.plan(messages)
 try:plan=parse_state(raw,bound)
 except (ValueError,TypeError) as e:
  # One logged format-only retry; no gold, execution or target labels supplied.
  llm.counts['state_format_retries']+=1
  messages+= [{'role':'assistant','content':raw},{'role':'user','content':'Return the same interpretation in the exact required JSON shape. Format error: '+str(e)}]
  raw=llm.plan(messages)
  try:plan=parse_state(raw,bound)
  except (ValueError,TypeError) as exc:raise N.M.InfrastructureFailure('State format failed twice: '+str(exc))
 quote_issues=[]
 if bound:
  user_texts=list(llm.previous)+[q]
  for k in ['relations','filters','outputs','grouping','ordering']:
   for i,c in enumerate(plan[k]):
    if c['evidence'] and not any(c['evidence'] in t for t in user_texts):quote_issues.append(f'{k}[{i}]: evidence is not a verbatim user quote')
 # Diagnostics expose unsupported quotes to the compiler; no candidate veto or gold rewrite.
 compiler_payload=dict(payload,proposed_state=plan,state_evidence_warnings=quote_issues)
 out=llm.chat([{'role':'system','content':COMPILER},{'role':'user','content':canonical(compiler_payload)}],max_tokens=4000,think=True)
 llm.last[-1].update(stage='sql',state_evidence_warnings=quote_issues)
 final=out.split('</think>')[-1].strip()
 sql=G._extract_sql(final)
 sc=' '.join(plan['standalone_question'].split())
 return 'STATE: '+canonical(plan)+'\nSELF-CONTAINED: '+sc+'\nSQL: '+sql
G.MODES['chainrw']=state_chain
N.M.ArmClient=Client
if __name__=='__main__':N.M.main()
