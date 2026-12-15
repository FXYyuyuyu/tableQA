"""Score frozen interventions and distinguish verified evidence from vote effects."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent

def read(path):
    return json.loads(path.read_text())

def compare(rows,arm,against):
    return [sum(r[arm] and not r[against] for r in rows),sum(r[against] and not r[arm] for r in rows)]

def summarize(grouped):
    arms=('A','Q','B','C')
    turns=[r for rs in grouped.values() for r in rs]
    dialogues=[]
    opportunities=Counter()
    for did,rs in grouped.items():
        im={arm:all(r[arm] for r in rs) for arm in arms}
        dialogues.append(im)
        wrong=[r for r in rs if not r['A']]
        if not wrong:
            continue
        if not all(r['pool'] for r in wrong):
            continue
        opportunities['A_failed_all_wrong_turns_covered']+=1
        for arm in ('Q','B','C'):
            opportunities[f'{arm}_can_correct_every_A_error']+=all(r[arm] for r in wrong)
            opportunities[f'{arm}_has_supported_answer_every_A_error']+=all(r[arm+'_eligible'] for r in wrong)
        opportunities['only_C_can_correct_every_A_error']+=all(r['C'] for r in wrong) and any(not r['B'] for r in wrong)
        opportunities['only_C_has_supported_answer_every_A_error']+=all(r['C_eligible'] for r in wrong) and any(not r['B_eligible'] for r in wrong)
    pairs=(('Q','A'),('B','Q'),('C','B'),('C','A'))
    return dict(turns=len(turns),dialogues=len(dialogues),opportunities=opportunities,
                QM={a:sum(r[a] for r in turns) for a in arms},IM={a:sum(r[a] for r in dialogues) for a in arms},
                paired={f'{a}-{b}':dict(QM=compare(turns,a,b),IM=compare(dialogues,a,b),
                      QM_flips=[[r['did'],r['tid'],r[a]] for r in turns if r[a]!=r[b]]) for a,b in pairs})

def grade(ds):
    path=HERE/f'plan_{ds}.json'
    expected=(HERE/f'plan_{ds}.sha256').read_text().strip()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    plan=read(path)
    native=read(BASE/f'e523_compact_roster/rows_full_{ds}.json')
    assert len(native)==len(plan['rows'])
    whole=defaultdict(list)
    heldout=defaultdict(list)
    stats=Counter()
    types=defaultdict(Counter)
    cases=[]
    for current,entry in zip(plan['rows'],native):
        a=entry['arms']['P167']
        r={k:current[k] for k in ('did','tid','db','q')}
        assert all(entry[k]==v for k,v in r.items())
        assert a['slots']==current['slots'] and a['chosen']==current['chosen']
        marks=dict(zip(a['slots'],a['ok']))
        marks[a['chosen']]=a['label']['ts']
        record=dict(r,A=a['label']['ts'],pool=any(a['ok']))
        for arm in ('Q','B','C'):
            info=current[arm]
            record[arm]=marks[info['sql']]
            record[arm+'_eligible']=any(a['ok'][i] for i in info['eligible'])
        evidence=current['notes']
        peers=current['peer_novel']
        stats['disagreement_and_original_wrong_pool_correct']+=bool(current['contrasts']) and not record['A'] and record['pool']
        stats['wrong_pool_correct_with_peer_evidence']+=bool(peers) and not record['A'] and record['pool']
        stats['wrong_pool_correct_with_own_or_text_evidence']+=bool(evidence) and not record['A'] and record['pool']
        stats['novel_peer_proofs']+=len(peers)
        directions=[]
        for note in evidence:
            outcome=[a['ok'][i] for i in (note['pass_slot'],note['fail_slot'])]
            topic=current['contrasts'][note['question_id']]['kind']
            g=types[topic]
            g['proofs']+=1
            g['correct_direction']+=outcome==[True,False]
            g['wrong_direction']+=outcome==[False,True]
            if note in peers:
                g['novel_peer_proofs']+=1
                g['novel_peer_correct_direction']+=outcome==[True,False]
                g['novel_peer_wrong_direction']+=outcome==[False,True]
                directions.append(outcome)
        stats['peer_correct_direction_turns']+=[True,False] in directions
        stats['peer_wrong_direction_turns']+=[False,True] in directions
        stats['peer_only_correct_eligible_turns']+=record['C_eligible'] and not record['B_eligible'] and not record['A']
        if evidence or ds=='sparc' and r['did']=='270' and r['tid']==3:
            cases.append(dict(record,slot_ts=a['ok'],recipient=current['recipient'],
                              contrasts=current['contrasts'],evidence=evidence,peer_novel=peers,
                              submissions={name:current[name] for name in ('Q','B','C')}))
        whole[r['did']].append(record)
        if r['db']!='debate':
            heldout[r['did']].append(record)
    result=dict(frozen_plan=expected,routing=plan['counts'],proof_counts=types,diagnostic=stats,
                full=summarize(whole),excluding_design_database=summarize(heldout),cases=cases)
    (HERE/f'results_{ds}.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
    print(ds, result['full'],stats,flush=True)

if __name__=='__main__':
    grade(sys.argv[1])
