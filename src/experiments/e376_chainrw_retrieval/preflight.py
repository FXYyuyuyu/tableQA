"""Exercise the actual isolated chainrw prompt path without a model call."""
import importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace as N
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('e376_gen',H/'generate.py');G=importlib.util.module_from_spec(spec);sys.modules[spec.name]=G;spec.loader.exec_module(G)
cfg=G.M.RunConfig.from_yaml(str(H/'cfg_sparc.yaml'))
class Fake:
 def __init__(self):self.prompts=[]
 def chat(self,messages,**kw):self.prompts.append(messages);return 'SELF-CONTAINED: List names of singers from France older than 30.\nSQL: SELECT name FROM singer WHERE country = \'France\' AND age > 30'
p=N(_pm=N(get_db_prompt=lambda *args:'CREATE TABLE singer(name TEXT,country TEXT,age INT);'),_args=None)
G.tls.exclude_db='singer';G.tls.partition=None;G.tls.excl=None
states=[N(commits=[]),N(commits=[N(carried_text='SELF-CONTAINED: List singers from France.',utterance='List singers from France.',pred_sql="SELECT * FROM singer WHERE country='France'")])]
first=[];examples={}
for mode in ['lex_control','semantic_rw']:
 for i,state in enumerate(states):
  G.tls.rw_mode=mode;G.tls.rw_demos=[];client=Fake()
  response=G.G.chainrw(cfg,client,p,state,'singer','Which are older than 30?' if i else 'List singers from France.',{})
  assert response.startswith('SELF-CONTAINED:') and 'SQL:' in response
  assert len(client.prompts)==1
  if i:
   assert len(G.tls.rw_demos)==4 and all(x['db']!='singer' for x in G.tls.rw_demos)
   examples[mode]=G.tls.rw_demos
   if mode=='lex_control':
    B=[r for r in G.G._rw_bank(cfg.chainrw_rwdemos) if G.T.keep_db(r['db'])];key=G.G._toks('List singers from France. Which are older than 30?')
    expected=sorted(B,key=lambda r:-len(key&r['_t'])/max(len(key|r['_t']),1))[:4]
    assert [r['source_row'] for r in expected]==[r['source_row'] for r in G.tls.rw_demos]
  else:assert not G.tls.rw_demos;first.append(client.prompts)
assert first[0]==first[1], 'First-turn confound'
assert examples['lex_control']!=examples['semantic_rw'], 'Semantic path did not actually change retrieval on diagnostic prompt'
assert all(r['db']!='hospital_1' for r in G.bank)
(H/'preflight.json').write_text(json.dumps(dict(complete=True,actual_model_calls=0,first_prompts_equal=True,lexical_matches_old_sort=True,semantic_path_differs=True,examples=examples),indent=2)+'\n')
print('PASS: actual prompt path, same first turn, real bge path, same-db exclusion, quarantined hospital source')
