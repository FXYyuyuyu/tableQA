"""Fixed first-turn panel; no candidate outcomes consulted."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent
rows=json.loads((H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text())
first=[t for t in rows if t['tid']==0]
targets=[t for t in first if not any(c['labels']['ts'] for c in t['cands'])]
controls=[t for t in first if any(c['labels']['ts'] for c in t['cands'])];used=set();out=[]
for t in sorted(targets,key=lambda t:int(t['did'])):
 c=min((c for c in controls if c['did'] not in used),key=lambda c:(c['db']!=t['db'],abs(len(c['q'].split())-len(t['q'].split())),int(c['did'])))
 used.add(c['did'])
 out.append(dict(target_did=t['did'],control_did=c['did'],same_db=t['db']==c['db']))
assert len(out)==38 and len(used)==38
(H/'panel_pairs.json').write_text(json.dumps(out,indent=2))
ids={str(v) for p in out for k,v in p.items() if k.endswith('_did')}
# Generation manifest deliberately contains no gold or correctness flag.
(H/'panel_inputs.jsonl').write_text(''.join(json.dumps(dict(did=t['did'],db=t['db'],question=t['q']),ensure_ascii=False)+'\n' for t in first if str(t['did']) in ids))
print('38 targets + 38 controls',sum(p['same_db'] for p in out),'same-db matches')
