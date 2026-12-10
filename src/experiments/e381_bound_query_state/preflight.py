"""Full control replay and real runner state-isolation tests; zero GPU calls."""
import copy,importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;sys.argv=['preflight','sparc']
spec=importlib.util.spec_from_file_location('e381_gen',H/'generate.py');G=importlib.util.module_from_spec(spec);sys.modules[spec.name]=G;spec.loader.exec_module(G)
M=G.N.M
from transformers import AutoTokenizer
cfg=M.RunConfig.from_yaml(str(H/'cfg_sparc.yaml'));pr=M.make_prompter(cfg);tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
raw=M.load_dialogues('sparc','train');ids=json.loads((G.R/cfg.dialog_ids).read_text());total=0
for i,idx in enumerate(ids):
 d=raw[idx];safe=dict(database_id=d['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in d['interaction']]);st=M.DialogueState(dialog_id=str(i),db_id=d['database_id']);c=G.Client(None,tok,{},{});c.did=str(i);c.mode='p6_control'
 G.N.tls.exclude_db=d['database_id'];G.N.tls.partition=None;G.N.tls.excl=None;G.N.tls.rw_mode=c.mode
 for j,t in enumerate(safe['interaction']):
  c.tid=j;c.previous=[x['utterance'] for x in safe['interaction'][:j]];G.N.tls.rw_demos=[];c.last=[]
  tr=M._run_turn(cfg,c,pr,st,i,safe,j);old=G.expected[str(i)][j]
  assert tr['response']==old['response'] and st.commits[-1].pred_sql==old['committed_sql'],(i,j)
  total+=1
 assert c.counts['attempted_calls']==0
print('Full control replay:',total,flush=True)
assert total==1233
plan=dict(standalone_question='What is the number of employees in each department?',population=dict(entity='physicians',tables=['Physician'],unit='physician'),relations=[],filters=[],outputs=[],grouping=[],ordering=[],changes=[],uncertainties=[])
class Fake:
 def __init__(self):self.messages=[]
 def chat(self,messages,**kw):
  self.messages.append(copy.deepcopy(messages))
  if kw['think'] is False:
   x=plan if 'these exact fields' in messages[0]['content'] else {'standalone_question':plan['standalone_question']}
   return G.canonical(x)
  return 'SELF-CONTAINED: What is the number of employees in each department?\nSQL: SELECT count(*) FROM Physician'
d=raw[ids[0]];safe=dict(database_id=d['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in d['interaction']]);c=G.Client(None,tok,{},{});c.did='0';c.client=Fake();states={a:M.DialogueState(dialog_id='0',db_id=d['database_id']) for a in ['rewrite2','bound_first','bound_state']}
G.N.tls.exclude_db=d['database_id'];G.N.tls.partition=None;G.N.tls.excl=None
first={};follow={}
for j in range(2):
 for mode,st in states.items():
  c.tid=j;c.mode=mode;c.previous=[x['utterance'] for x in safe['interaction'][:j]];c.last=[];G.N.tls.rw_mode=mode;G.N.tls.rw_demos=[]
  n=len(c.client.messages);tr=M._run_turn(cfg,c,pr,st,0,safe,j)
  if j==0:first[mode]=tr['response']
  else:follow[mode]=c.client.messages[n:]
  if mode!='bound_first' or j==0:assert 'STATE: ' in st.commits[-1].carried_text
assert first['bound_first']==first['bound_state']
assert c.counts['shared_calls']>=2
assert len(follow['bound_first'])==1 and 'proposed_state' not in json.dumps(follow['bound_first'])
assert len(follow['bound_state'])==2
p=json.loads(follow['bound_state'][0][1]['content']);assert p['previous_prediction']['state']==plan and p['previous_prediction']['sql']
assert p['earlier_user_questions']==[safe['interaction'][0]['utterance']]
assert all(k not in p for k in ['gold','sqls','future_questions'])
try:G.parse_state('{}',True)
except ValueError:pass
else:raise AssertionError('Malformed state accepted')
assert G.canonical(dict(reversed(list(plan.items()))))==G.canonical(plan)
(H/'preflight.json').write_text(json.dumps(dict(complete=True,control_replayed_turns=total,control_replayed_dialogues=420,actual_model_calls=0,persistent_state_survives_runner=True,bound_first_shares_first_outputs=True,follow_factor_isolation=True,canonical_serialization=True),indent=2)+'\n')
print('PASS persistent state and factor isolation')
