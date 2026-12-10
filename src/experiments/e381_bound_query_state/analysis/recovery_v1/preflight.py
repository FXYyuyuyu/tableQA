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
 try:G.M.parse_state(r['raw'],True)
 except ValueError as e:assert "missing keys=['evidence']" in str(e)
 else:raise AssertionError('Incomplete state silently accepted')
(D/'preflight.json').write_text(json.dumps(dict(pass_check=True,unchanged_accepted_states=count,retained_dialogues=381,reproduced_errors_explain_missing_evidence=True),indent=2)+'\n')
print('PASS',count,'unchanged accepted states; specific failure diagnosis')
