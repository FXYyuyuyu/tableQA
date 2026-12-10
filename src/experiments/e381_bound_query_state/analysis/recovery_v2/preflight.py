import importlib.util,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent;H=D.parents[1];sys.argv=['preflight','sparc']
s=importlib.util.spec_from_file_location('e381_rec_test',D/'generate.py');G=importlib.util.module_from_spec(s);sys.modules[s.name]=G;s.loader.exec_module(G)
count=0
for d in map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines()):
 assert d['request_counts'].get('state_format_retries',0)==0
 for t in d['turns']:
  for name,a in t['arms'].items():
   if a['response'].startswith('STATE: '):
    text=a['response'].splitlines()[0][7:];assert G.M.canonical(G.M.parse_state(text,name!='rewrite2'))==text;count+=1
fail=json.loads((H/'analysis/format_failure_reproduction.json').read_text())
for r in fail:
 x=G.M.parse_state(r['raw'],True);assert x['outputs'][0]['evidence']==''
 assert x['outputs'][0]['meaning']=='appointment'
 # Structural content preserved; no evidence invented.
 original=json.loads(r['raw']);original['outputs'][0]['evidence']='';assert x==original
(D/'preflight.json').write_text(json.dumps(dict(pass_check=True,unchanged_accepted_states=count,retained_dialogues=381,missing_evidence_remains_unknown=True),indent=2)+'\n')
print('PASS',count,'unchanged accepted states; missing evidence explicitly unknown')
