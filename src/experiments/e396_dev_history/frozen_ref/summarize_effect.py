from pathlib import Path
import json
import sys
from collections import Counter
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from audit_chapter import paired, read
from summarize import counts
result={}
for ds,n,d in [('sparc',1203,422),('cosql',1007,293)]:
    rows=read(out/f'paired_{ds}.json')
    assert len(rows)==n and len(set(r['did'] for r in rows))==d
    assert (out/f'pred_{ds}_typed_select.sql').read_bytes()==(out.parent.parent/'e358_select_fullstack'/f'pred_{ds}_typed_select.sql').read_bytes()
    stats=Counter()
    triggered=set()
    for r in rows:
        did=r['did'];t=read(out/ds/(did+'.json'))['turns'][r['tid']]
        b=r['arms']['typed_select'];a=r['arms']['frozen_ref']
        if t['interventions']:triggered.add(did)
        stats['written_slots']+=len(t['interventions'])
        stats['generated_slots']+=len(t['generated'])
        for k in t['interventions']:
            stats['slot_wins']+= a['slots'][k] and not b['slots'][k]
            stats['slot_losses']+= b['slots'][k] and not a['slots'][k]
        if did not in triggered: assert a==b
    stats['dialogs']=len(triggered)
    numer,_=counts(rows,'frozen_ref')
    result[ds]=dict(stats=stats,coverage=100*numer[:,1].sum()/n,effect=paired(rows,'frozen_ref','typed_select'),metrics=read(out/'report.json')['datasets'][ds]['frozen_ref']['metrics'])
print(json.dumps(result,indent=2))
(out/'paired_report.json').write_text(json.dumps(result,indent=2))
