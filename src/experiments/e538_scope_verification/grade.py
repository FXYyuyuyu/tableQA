"""Score the frozen read-only decisions using existing test-suite labels."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from scope import evaluate, simplify, atom
from sqlglot import parse_one

HERE=Path(__file__).resolve().parent
BASE=HERE.parent

def read(path):
    return json.loads(path.read_text())

def scope_object(note):
    groups=[]
    for branch in note['scope']:
        groups.append({atom(parse_one(term,read='sqlite')) for term in branch})
    assert all(None not in group for group in groups)
    return dict(note,scope=simplify(groups))

def wins(records,a,b):
    return {'win':sum(r[a] and not r[b] for r in records),
            'loss':sum(r[b] and not r[a] for r in records)}

def run(ds):
    file=HERE/f'plan_{ds}.json'
    digest=(HERE/f'plan_{ds}.sha256').read_text().strip()
    assert digest==hashlib.sha256(file.read_bytes()).hexdigest()
    plan=read(file)
    archive=read(BASE/f'e523_compact_roster/rows_full_{ds}.json')
    assert len(archive)==len(plan['rows'])
    grouped=defaultdict(list)
    audit=Counter()
    details=[]
    for r,ref in zip(plan['rows'],archive):
        assert all(r[k]==ref[k] for k in ('did','tid','q','db'))
        native=ref['arms']['P167']
        assert r['slots']==native['slots'] and r['chosen']==native['chosen']
        a=native['label']['ts']
        correct=dict(zip(r['slots'],native['ok']))
        assert r['chosen'] not in correct or correct[r['chosen']]==a
        correct[r['chosen']]=a
        b,c=(correct[r[arm]['sql']] for arm in ('B','C'))
        pool=any(native['ok'])
        b_possible,c_possible=(any(native['ok'][i] for i in r[arm]['eligible']) for arm in ('B','C'))
        # This ignores recipient binding, conflict resolution and unknown alternatives.
        # It is a diagnostic for where the scope says something about a correct candidate.
        single_notes=[note for note in r['evidence'] if note['submitted']=='exclude'
                      and any(ok and v=='support' for ok,v in zip(native['ok'],note['checks']))]
        own_signal=any(note['source']==r['recipient'] for note in single_notes)
        pool_signal=bool(single_notes)
        mark=dict(did=r['did'],tid=r['tid'],A=a,B=b,C=c,pool=pool,B_possible=b_possible,
                  C_possible=c_possible,own_signal=own_signal,pool_signal=pool_signal)
        grouped[r['did']].append(mark)
        if r['evidence']:
            audit['wrong_submission_with_scope']+=not a
            audit['wrong_submission_pool_has_solution_with_scope']+=not a and pool
            audit['correct_submission_with_scope']+=a
            audit['wrong_turn_contrast_any_source']+=not a and pool_signal
            audit['wrong_turn_contrast_own_source']+=not a and own_signal
            audit['wrong_turn_contrast_peer_source_only_attributed']+=not a and pool_signal and not own_signal and r['recipient'] is not None
            audit['wrong_turn_contrast_no_recipient']+=not a and pool_signal and r['recipient'] is None
            audit['correct_submission_any_note_excludes']+=a and any(n['submitted']=='exclude' for n in r['evidence'])
            audit['correct_submission_own_note_excludes']+=a and any(n['submitted']=='exclude' and n['source']==r['recipient'] for n in r['evidence'])
            audit['failure_with_correct_scope_excluded']+=not a and any(
                any(ok and v=='exclude' for ok,v in zip(native['ok'],n['checks'])) for n in r['evidence'])
            if not pool:
                matching=[n['sender_name'] for n in r['evidence'] if r['recipient'] is not None
                          and n['source']!=r['recipient'] and all(v=='exclude' for v in n['checks'])
                          and evaluate(ds,r['db'],ref['gold'],scope_object(n))=='support']
                if matching:
                    audit['peer_gold_scope_no_pool_expression']+=1
                    mark['peer_gold_scope_no_pool_expression']=matching
            if pool_signal or b!=a or c!=a or a and any(n['submitted']=='exclude' for n in r['evidence']) or mark.get('peer_gold_scope_no_pool_expression'):
                details.append(dict(mark,db=r['db'],question=r['q'],slot_ts=native['ok'],
                                    recipient=r['recipient'],B_status=r['B']['status'],C_status=r['C']['status']))
    whole=[]
    opportunities=defaultdict(list)
    for did,rs in grouped.items():
        whole.append(dict(did=did,**{k:all(r[k] for r in rs) for k in ('A','B','C')}))
        wrong=[r for r in rs if not r['A']]
        if all(r['pool'] for r in rs):
            opportunities['whole_pool'].append(did)
        if not wrong or not all(r['pool'] for r in wrong):
            continue
        opportunities['pool'].append(did)
        for name in ('own_signal','pool_signal','B_possible','C_possible','B','C'):
            if all(r[name] for r in wrong):
                opportunities[name].append(did)
        if all(r['C'] for r in wrong) and any(not r['B'] for r in wrong):
            opportunities['peer_exclusive'].append(did)
        if all(r['C_possible'] for r in wrong) and any(not r['B_possible'] for r in wrong):
            opportunities['peer_exclusive_with_relaxed_uniqueness'].append(did)
    benchmark=len(opportunities['whole_pool'])-sum(r['A'] for r in whole)
    assert benchmark=={'sparc':41,'cosql':50}[ds]
    turns=[r for rs in grouped.values() for r in rs]
    result=dict(sha256=digest,dialogues=len(whole),turns=len(turns),planning=plan['stats'],audit=audit,
                whole_pool_minus_base=benchmark,
                opportunities={k:opportunities[k] for k in ('whole_pool','pool','pool_signal','own_signal','B_possible','C_possible',
                               'B','C','peer_exclusive','peer_exclusive_with_relaxed_uniqueness')},
                totals={arm:{'QM':sum(r[arm] for r in turns),'IM':sum(r[arm] for r in whole)} for arm in ('A','B','C')},
                paired={f'{a}-{b}':{'QM':wins(turns,a,b),'IM':wins(whole,a,b),
                        'IM_flips':[r['did'] for r in whole if r[a]!=r[b]]}
                        for a,b in (('B','A'),('C','A'),('C','B'))},details=details)
    (HERE/f'results_{ds}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(ds,'oracle scopes:',{k:len(v) for k,v in result['opportunities'].items()},
          'paired:',result['paired'],'audit:',audit,flush=True)

if __name__=='__main__':
    run(sys.argv[1])
