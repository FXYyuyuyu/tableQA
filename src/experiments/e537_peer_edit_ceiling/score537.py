"""Grade frozen proposals and compute category-level whole-dialogue bounds."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
DATASET=sys.argv[1]
SUFFIX='_guarded' if '--guarded' in sys.argv else ''
sys.argv=sys.argv[:2]
sys.path.insert(0,str(EXPS/'e526_specialized_trio'))
import score526
from edits import execute

TYPES=('display','comparison','entity','all')

def load(path):
    return json.loads(path.read_text())

def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2))

def win_loss(data, compared, reference):
    return {
        'win':sum(r[compared] and not r[reference] for r in data),
        'loss':sum(r[reference] and not r[compared] for r in data),
    }

def summarize(by_dialogue):
    turns=[r for rs in by_dialogue.values() for r in rs]
    whole={did:{k:all(r[k] for r in rs) for k in (
        'cover_base','cover_own','cover_peer','selected_base','selected_own','selected_peer')}
           for did,rs in by_dialogue.items()}
    peers_only=[r for r in turns if r['cover_peer'] and not r['cover_own']]
    opportunities=[did for did,v in whole.items()
                   if not v['selected_base'] and not v['selected_own'] and v['cover_peer'] and not v['cover_own']]
    return dict(proposal_turns=sum(r['proposed'] for r in turns),
                vote_unanimous_proposal_turns=sum(r['unanimous'] and r['proposed'] for r in turns),
                peer_proposal_turns=sum(r['peer_proposed'] for r in turns),
                own_proposal_turns=sum(r['own_proposed'] for r in turns),
                peer_exclusive_coverage=len(peers_only),
                peer_exclusive_at_unanimous=sum(r['unanimous'] for r in peers_only),
                peer_exclusive_rounds=[[r['did'],r['tid']] for r in peers_only],
                cover_rounds={k:sum(r[f'cover_{k}'] for r in turns) for k in ('base','own','peer')},
                cover_dialogues={k:sum(r[f'cover_{k}'] for r in whole.values()) for k in ('base','own','peer')},
                only_peer_can_cover_dialogue=opportunities,
                all_slots_covered_but_own_not=sum(r['cover_peer'] and not r['cover_own'] for r in whole.values()),
                selected_rounds={k:sum(r[f'selected_{k}'] for r in turns) for k in ('base','own','peer')},
                selected_dialogues={k:sum(r[f'selected_{k}'] for r in whole.values()) for k in ('base','own','peer')},
                actual_qm_peer_vs_own=win_loss(turns,'selected_peer','selected_own'),
                actual_im_peer_vs_own=win_loss(whole.values(),'selected_peer','selected_own'),
                actual_qm_peer_vs_base=win_loss(turns,'selected_peer','selected_base'),
                actual_im_peer_vs_base=win_loss(whole.values(),'selected_peer','selected_base'),
                actual_im_flip_ids=[did for did,r in whole.items() if r['selected_own']!=r['selected_peer']],
                actual_qm_flip_ids=[[r['did'],r['tid']] for r in turns if r['selected_own']!=r['selected_peer']],
                operations=dict(Counter(e for r in turns for e in r['operations'])))

def run(ds):
    manifest=load(HERE/f'plan_{ds}{SUFFIX}.json')
    ref=load(EXPS/f'e523_compact_roster/rows_full_{ds}.json')
    raw=load(EXPS/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
    rows=manifest['rows']
    assert len(rows)==len(ref)==len(raw)==score526.EXPECTED[ds][1]
    labels={}
    jobs=set()
    def identity(r,sql):
        return 'train',ds,r['db'],sql,r['gold']
    def record(token,correct):
        assert token not in labels or labels[token]==correct,token
        labels[token]=correct
    for row,ref_row,gold_row in zip(rows,ref,raw):
        assert all(row[k]==ref_row[k]==gold_row[k] for k in ('did','tid','db','q'))
        base=ref_row['arms']['P167']
        assert base['slots']==row['slots'] and base['chosen']==row['chosen']
        for sql,ok in zip(row['slots'],base['ok']):
            record(identity(gold_row,sql),ok)
        record(identity(gold_row,base['chosen']),base['label']['ts'])
        jobs.update(identity(gold_row,e['sql']) for e in row['edges'])
    score526.HERE=HERE
    (HERE/'score_cache').mkdir(exist_ok=True)
    labels.update((job,r['ts']) for job,r in score526.label(ds,jobs-labels.keys()).items())
    grouped={t:defaultdict(list) for t in TYPES}
    details=[]
    for row,ref_row,gold_row in zip(rows,ref,raw):
        base=ref_row['arms']['P167']
        flag=lambda sql:labels[identity(gold_row,sql)]
        # The submission guard can synthesize an extra output. Keep preselection
        # coverage restricted to the three candidates throughout the audit.
        present=any(base['ok'])
        signatures=[execute(ds,row['db'],s)[1] for s in row['slots']] if row['edges'] else []
        unanimous=len(signatures)==3 and signatures[0] is not None and len(set(signatures))==1
        for t in TYPES:
            edges=[e for e in row['edges'] if t=='all' or e['type']==t]
            own=[e for e in edges if e['sender']==e['recipient']]
            across=[e for e in edges if e['sender']!=e['recipient']]
            selection=row['selected']['null' if t=='all' else t]
            result=dict(did=row['did'],tid=row['tid'],unanimous=unanimous,proposed=bool(edges),
                        own_proposed=bool(own),peer_proposed=bool(across),cover_base=present,
                        cover_own=present or any(flag(e['sql']) for e in own),
                        cover_peer=present or any(flag(e['sql']) for e in edges),
                        selected_base=base['label']['ts'],selected_own=flag(selection['own']),
                        selected_peer=flag(selection['peer']),operations=sorted({e['operation'] for e in edges}))
            grouped[t][row['did']].append(result)
        if row['edges']:
            details.append(dict(did=row['did'],tid=row['tid'],db=row['db'],q=row['q'],base_ok=base['ok'],
                                selected=row['selected'],
                                edges=[dict(e,ts=flag(e['sql'])) for e in row['edges']]))
    size=score526.EXPECTED[ds][0]
    assert all(len(v)==size for v in grouped.values())
    write(HERE/f'grade_details_{ds}{SUFFIX}.json',details)
    result=dict(ds=ds,dialogues=size,turns=len(rows),planning=manifest['counts'],
                distinct_generated_jobs=len(jobs),by_type={k:summarize(v) for k,v in grouped.items()})
    write(HERE/f'results_{ds}{SUFFIX}.json',result)
    print(ds,json.dumps(result),flush=True)

if __name__=='__main__':
    run(DATASET)
