"""Check both independent reasons needed to resolve the design regression."""
from pathlib import Path
import json

from plan541 import HERE, read, decision

def run():
    plan=read(HERE/'plan_sparc.json')
    row=next(r for r in plan['rows'] if r['did']=='270' and r['tid']==3)
    text=[n for n in row['notes'] if n['source']=='text']
    assert {row['contrasts'][n['question_id']]['kind'] for n in text}=={'grain','role'}
    by_reason={}
    for n in text:
        kind=row['contrasts'][n['question_id']]['kind']
        by_reason[kind]=decision('sparc',row,[n])
        assert by_reason[kind]['sql']==row['chosen']
    joined=decision('sparc',row,text)
    assert joined['sql']==row['slots'][2] and row['Q']==row['B']==row['C']
    (HERE/'regression_270.json').write_text(json.dumps(dict(original=row['chosen'],proofs=text,contrasts=row['contrasts'],
                                            single_check=by_reason,both_checks=joined,
                                            new_peer_proofs=row['peer_novel']),ensure_ascii=False,indent=2))
    print('Both independent checks are necessary in the design regression.')

if __name__=='__main__':
    run()
