import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('devgen',H/'generate.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
cfg,_,tok,p=M.setup()
old={x['did']:x for x in map(json.loads,(H.parent/'e386_state_causality/dialogs_sparc.jsonl').read_text().splitlines())}
first={x['did']:x for x in map(json.loads,(H.parent/'e379_first_joint/dialogs_sparc.jsonl').read_text().splitlines())}
M.OLD=old
M.CASE_MAP={did:d['turns'][0]['arms']['role_links']['requests'][0]['first_example_id'] for did,d in old.items()}
Base=M.Client
class Cached(Base):
 def __init__(self,*a):
  super().__init__(*a)
  for t in old[self.did]['turns']:
   tr=t['arms']['role_links']
   for req in tr['requests']:self.cache[req['prompt_sha256']]=(tr['response'],'frozen_train')
 def call(self,*a,**kw):raise RuntimeError('Unexpected prompt: train replay cache miss')
M.Client=Cached
n=0
for did,d in old.items():
 inp=dict(database_id=d['db'],interaction=[dict(utterance=t['arms']['role_links']['question'],query='') for t in d['turns']])
 out=M.run_one(int(did),inp,cfg,tok,p)
 for a,b in zip(out['turns'],d['turns']):
  for key in ['response','committed_sql','history_carried','grounded_state']:assert a['arms']['role_links'][key]==b['arms']['role_links'][key],(did,a['tid'],key)
  n+=1
assert n==1233
(H/'generation_preflight.json').write_text(json.dumps(dict(pass_replay=True,dialogues=len(old),turns=n,model_calls=0),indent=2))
print('PASS',len(old),n,flush=True)
