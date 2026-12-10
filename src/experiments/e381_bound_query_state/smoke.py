"""Synthetic protocol smoke; no benchmark target or gold, no accuracy scoring."""
import importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace as NS
H=Path(__file__).resolve().parent;sys.argv=['smoke','sparc'];spec=importlib.util.spec_from_file_location('e381_smoke_gen',H/'generate.py');G=importlib.util.module_from_spec(spec);sys.modules[spec.name]=G;spec.loader.exec_module(G)
from transformers import AutoTokenizer
c=G.Client(None,AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True),{},{});c.did='0';c.mode='bound_state'
schema='CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT); CREATE TABLE loan (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id), amount REAL);'
p=NS(_pm=NS(get_db_prompt=lambda *args:schema),_args=None);state=NS(commits=[]);outputs=[]
questions=['How many customers have at least one loan?','Of those, how many live in Rome?']
for j,q in enumerate(questions):
 c.tid=j;c.previous=questions[:j];c.last=[];G.N.tls.rw_demos=[]
 response=G.state_chain(None,c,p,state,'synthetic',q,None)
 assert response.startswith('STATE: ') and '\nSQL: SELECT' in response
 outputs.append(dict(response=response,requests=c.last));state.commits.append(NS(carried_text=response,pred_sql=response.split('\nSQL: ',1)[1]))
(H/'smoke.json').write_text(json.dumps(dict(protocol_pass=True,benchmark_samples_used=0,counts=dict(c.counts),outputs=outputs),ensure_ascii=False,indent=2)+'\n')
print('PASS synthetic two-turn live JSON/state/SQL protocol',dict(c.counts))
