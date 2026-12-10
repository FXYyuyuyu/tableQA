import json
import sys
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from audit_chapter import read,paired
from summarize import counts

result={}
for ds,total in [('sparc',1203),('cosql',1007)]:
    base=read(OUT.parent/'history'/f'paired_{ds}.json')
    rows=read(OUT/f'paired_{ds}.json')
    assert len(rows)==len(base)==total
    stats=Counter()
    triggered=set()
    for r,b in zip(rows,base):
        assert (r['did'],r['tid'],r['db'])==(b['did'],b['tid'],b['db'])
        did=r['did'];j=r['tid']
        t=read(OUT/ds/(did+'.json'))['turns'][j]
        a=r['arms']['rescue'];ref=b['arms']['independent']
        r['arms']['independent']=ref
        if t['interventions']:
            triggered.add(did)
            stats['trigger_turns']+=1
        stats['generated']+=len(t['generated'])
        for k in t['interventions']:
            stats['rescued_slots']+=1
            stats['slot_wins']+=int(a['slots'][k] and not ref['slots'][k])
            stats['slot_losses']+=int(ref['slots'][k] and not a['slots'][k])
        if t['interventions']:
            stats['immediate_coverage_wins']+=int(a['support']>0 and not ref['support'])
            stats['immediate_coverage_losses']+=int(ref['support']>0 and not a['support'])
            stats['immediate_turn_wins']+=int(a['final']['ts'] and not ref['final']['ts'])
            stats['immediate_turn_losses']+=int(ref['final']['ts'] and not a['final']['ts'])
        if did not in triggered: assert a==ref
    stats['trigger_dialogues']=len(triggered)
    result[ds]=dict(counts=stats,paired=paired(rows,'rescue','independent'),metrics=read(OUT/'report.json')['datasets'][ds]['rescue']['metrics'])
    print(ds,result[ds])
(OUT/'paired_report.json').write_text(json.dumps(result,indent=2)+'\n')
