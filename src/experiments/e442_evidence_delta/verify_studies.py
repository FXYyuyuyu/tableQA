"""Independently reconstruct paired turn/dialogue counts and check input-only controls."""
from collections import Counter,defaultdict
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
def read(p):
    return json.loads(p.read_text())

def counts(rows,a,b):
    groups=defaultdict(list)
    def direction(pairs):
        return [sum(x and not y for x,y in pairs),sum(y and not x for x,y in pairs)]
    for r in rows:
        groups[r['did']].append((r['labels'][a]['ts'],r['labels'][b]['ts']))
    return dict(zip(('turn_wins','turn_losses','dialogue_wins','dialogue_losses'),
                    direction([p for g in groups.values() for p in g])+direction([(all(x for x,y in g),all(y for x,y in g)) for g in groups.values()])))

def main():
    n=0
    storage=Counter()
    for dirname in ('e442_evidence_delta','e443_count_referent','e444_paired_referent','e445_projected_membership'):
        for f in (EXPS/dirname/'requests').glob('*.json'):
            p=read(f)
            assert p['body']['model']=='Qwen3-8B'
            storage[dirname]+=1
    for ds in ('sparc','cosql'):
        p=EXPS/'e443_count_referent'
        z=EXPS/'e445_projected_membership'
        report=read(HERE/f'report_{ds}.json')
        for folder,filename,pairs in [(HERE,'paired_chain',report['chain']['pairs']),(HERE,'paired_pool',report['pool']['pairs']),
                (p,'paired',read(p/'report.json')[ds]['pairs']),(z,'paired_trace',read(z/'trace_report.json')[ds])]:
            rows=read(folder/f'{filename}_{ds}.json')
            assert len({(r['did'],r['tid']) for r in rows})==len(rows)
            for k,v in pairs.items():
                assert counts(rows,*k.split('-'))==v['counts']
                n+=1
        e444=EXPS/'e444_paired_referent'
        outcomes=read(e444/f'paired_{ds}.json')
        ids=[e['did'] for p in outcomes for e in p['ends']]
        assert len(ids)==len(set(ids))
        assert not set(ids)&{p['did'] for p in read(z/f'panel_{ds}.json')}
        for part,a in read(e444/'report.json')[ds].items():
            pairs=[p for p in outcomes if part=='all' or p['category']==part]
            assert len(pairs)==a['pairs']
            for arm,m in a['arms'].items():
                assert m['both']==sum(all(e['labels'][arm]['ts'] for e in p['ends']) for p in pairs)
                n+=1
        assert all(not c['accepted'] for c in read(z/'probe_cases.json'))
    summary=dict(checks=n,stored_physical_requests=storage)
    (HERE/'verification.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    main()
