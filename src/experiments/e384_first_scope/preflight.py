import json
import generate as G
from pathlib import Path
cfg=G.RunConfig.from_yaml(str(G.H/'cfg_sparc.yaml'));G.TR._DROP=set(json.loads((G.R/cfg.demo_drop).read_text()))
raw=G.load_dialogues('sparc','train');ids=json.loads((G.R/cfg.dialog_ids).read_text());tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True);p=G.make_prompter(cfg)
old={x['did']:x for x in map(json.loads,(G.H.parent/'e379_first_joint/dialogs_sparc.jsonl').read_text().splitlines())};changed=[]
for i,index in enumerate(ids):
 d=raw[index];db=d['database_id'];q=d['interaction'][0]['utterance'];d=dict(database_id=db,interaction=[dict(utterance=q,query='')]);G.TR._TLS.exclude_db=db;G.TR._TLS.partition=None;G.TR._TLS.excl=None
 prev=old[str(i)]['turns'][0]['arms']['p6_control'];c=G.Client(None,tok,str(i),{r['prompt_sha256']:prev['response'] for r in prev['requests']},prev);c.mode='p6_control';state=G.DialogueState(dialog_id=str(i),db_id=db)
 t=G._run_turn(cfg,c,p,state,i,d,0);assert t['response']==prev['response'] and t['question']==q
 if t['pred_sql']!=prev['pred_sql']:changed.append(dict(did=str(i),before=prev['pred_sql'],after=t['pred_sql']))
G.write('preflight.json',dict(pass_check=True,replayed_first_turns=len(ids),changed_submissions=changed,actual_model_calls=0))
print('PASS',len(ids),changed)
