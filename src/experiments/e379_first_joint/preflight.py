import copy,importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;sys.argv=['preflight','sparc']
spec=importlib.util.spec_from_file_location('e379_G',H/'generate.py');G=importlib.util.module_from_spec(spec);sys.modules[spec.name]=G;spec.loader.exec_module(G)
M=G.N.M
from transformers import AutoTokenizer
cfg=M.RunConfig.from_yaml(str(H/'cfg_sparc.yaml'));pr=M.make_prompter(cfg);tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
raw=M.load_dialogues('sparc','train');ids=json.loads((G.R/cfg.dialog_ids).read_text());did=1;orig=raw[ids[did]];d=dict(database_id=orig['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in orig['interaction']]);db=d['database_id'];G.N.tls.exclude_db=db;G.N.tls.partition=None;G.N.tls.excl=None
teacher={(str(did),j):dict(db=db,q=t['utterance']) for j,t in enumerate(d['interaction'])}
class Fake:
 def __init__(self):self.messages=[]
 def chat(self,messages,**kwargs):self.messages.append(copy.deepcopy(messages));return 'SELF-CONTAINED: A test question.\nSQL: SELECT 1'
prompts={};sources={}
for arm in ['p0_control','p0_first','p6_control','p6_first']:
 state=M.DialogueState(dialog_id=str(did),db_id=db);client=G.Client(None,tok,teacher,{});client.client=Fake();client.did=str(did);client.mode=arm;G.N.tls.rw_mode=arm;prompts[arm]=[]
 for j in range(min(2,len(d['interaction']))):
  client.tid=j;client.previous=[t['utterance'] for t in d['interaction'][:j]];client.last=[];G.N.tls.rw_demos=[]
  trace=M._run_turn(cfg,client,pr,state,did,d,j);assert trace['response'];prompts[arm].append(client.client.messages[-1]);meta=client.last[-1]
  assert bool(meta['first_example_id'])==(j==0 and arm.endswith('_first'))
  if meta['first_example_id']:assert meta['first_example_db']!=db;sources[arm]=meta['first_example_db']
for host in ['p0','p6']:
 assert prompts[host+'_control'][0]!=prompts[host+'_first'][0]
 assert prompts[host+'_control'][1]==prompts[host+'_first'][1], 'Intervention leaked to follow-up prompt with identical predicted histories'
assert sources['p0_first']!=sources['p6_first']
assert prompts['p0_control'][0]!=prompts['p6_control'][0], 'Host paradigms accidentally collapsed'
(H/'preflight.json').write_text(json.dumps(dict(complete=True,actual_model_calls=0,first_only_intervention=True,own_history_followup_checked=True,different_host_paradigms=True,cross_database_sources=sources),indent=2)+'\n')
print('PASS first-only injection, distinct source DBs and paradigms, unchanged follow-up prompt under identical own histories')
