"""Verify the two reported e537 errors using original SQL and earlier bad proposals."""
import json
from pathlib import Path

from scope import evidence, evaluate

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

plan=read(HERE/'plan_sparc.json')['rows']
previous=read(HERE.parent/'e537_peer_edit_ceiling'/'grade_details_sparc.json')
checks=[]
for did in ('297','364'):
    dialogue=[row for row in plan if row['did']==did]
    row=dialogue[2]
    note=evidence('sparc',row['db'],dialogue[:2],row['recipient'],row['q'])
    assert note is not None and len(note['scope'])==2
    original=evaluate('sparc',row['db'],row['chosen'],note)
    assert original=='support'
    errors=next(r for r in previous if r['did']==did and r['tid']==2)
    prior_failures=sorted({edge['sql'] for edge in errors['edges']})
    exclusions={sql:evaluate('sparc',row['db'],sql,note) for sql in prior_failures}
    assert all(verdict=='exclude' for verdict in exclusions.values()),exclusions
    assert row['B']['sql']==row['C']['sql']==row['chosen']
    checks.append(dict(did=did,tid=row['tid'],quote=row['q'],original=original,previous_invalid=exclusions))
(HERE/'regressions.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
print('Both original submissions supported and all prior invalid edits excluded.')
