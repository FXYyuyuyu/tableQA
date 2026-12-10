"""Replay all frozen lexical trajectories and test prompt factors without GPU calls."""
import copy,importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;sys.argv=['preflight','sparc']
sp=importlib.util.spec_from_file_location('e378_gen',H/'generate.py');G=importlib.util.module_from_spec(sp);sys.modules[sp.name]=G;sp.loader.exec_module(G)
M=G.N.M
from transformers import AutoTokenizer
cfg=M.RunConfig.from_yaml(str(H/'cfg_sparc.yaml'));pr=M.make_prompter(cfg);tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
raw=M.load_dialogues('sparc','train');ids=json.loads((G.R/cfg.dialog_ids).read_text());previous={d['did']:d for d in map(json.loads,(G.P/'dialogs_sparc.jsonl').read_text().splitlines())}
total=0;sample=None
for i,idx in enumerate(ids):
 d=raw[idx];safe=dict(database_id=d['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in d['interaction']]);st=M.DialogueState(dialog_id=str(i),db_id=d['database_id']);client=G.Client(None,tok,{},{});client.did=str(i);client.mode='lex_control'
 G.N.tls.exclude_db=d['database_id'];G.N.tls.partition=None;G.N.tls.excl=None;G.N.tls.rw_mode='lex_control'
 for j,t in enumerate(safe['interaction']):
  client.tid=j;client.previous=[x['utterance'] for x in safe['interaction'][:j]];G.N.tls.rw_demos=[];client.last=[]
  if j==1 and sample is None:sample=(copy.deepcopy(st),copy.deepcopy(safe),i,j)
  trace=M._run_turn(cfg,client,pr,st,i,safe,j);old=previous[str(i)]['turns'][j]['arms']['lex_control']
  assert trace['response']==old['response'] and st.commits[-1].pred_sql==old['committed_sql'],(i,j)
  total+=1
 assert client.counts['attempted_calls']==0
 assert all(req.get('shared_from')=='e376_final_output' for req in client.last)
print('Replayed',total,'turns without a model call',flush=True)
class Fake:
 def __init__(self):self.messages=[]
 def chat(self,messages,**kwargs):self.messages.append(copy.deepcopy(messages));return 'SELF-CONTAINED: Test.\nSQL: SELECT 1'
prompts={}
for arm in ['history_only','scope_only','scope_history']:
 st,d,i,j=copy.deepcopy(sample);G.N.tls.exclude_db=d['database_id'];G.N.tls.rw_mode=arm;G.N.tls.rw_demos=[]
 c=G.Client(None,tok,{},{});c.did=str(i);c.tid=j;c.previous=[x['utterance'] for x in d['interaction'][:j]];c.mode=arm;c.client=Fake()
 M._run_turn(cfg,c,pr,st,i,d,j);assert len(c.client.messages)==1;prompts[arm]=c.client.messages[0]
 joined=json.dumps(prompts[arm]);assert ('Earlier user questions in chronological order' in joined)==(arm in ['history_only','scope_history']);assert ('Compile each relation at its intended scope' in joined)==(arm in ['scope_only','scope_history'])
assert total==1233
(H/'preflight.json').write_text(json.dumps(dict(complete=True,replayed_dialogues=420,replayed_turns=total,actual_model_calls=0,source_replay='e376 final two-line response, original thinking not archived',factor_isolation_passed=True),indent=2)+'\n')
print('PASS factor isolation and full lexical replay')
