"""Check reported paired counts and splits independently of the experimentation scorer."""
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]


def read(p):
    return json.loads(p.read_text())


def counts(rows,new,base):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['did']].append(r)
    def direction(a,b):
        return sum(x and not y for x,y in zip(a,b)),sum(y and not x for x,y in zip(a,b))
    turns=lambda arm:[r['labels'][arm]['ts'] for r in rows]
    groups=lambda arm:[all(r['labels'][arm]['ts'] for r in g) for g in grouped.values()]
    tw,tl=direction(turns(new),turns(base))
    dw,dl=direction(groups(new),groups(base))
    return dict(turn_wins=tw,turn_losses=tl,dialogue_wins=dw,dialogue_losses=dl)


def verify_pairs(rows,result):
    seen=set()
    for r in rows:
        key=r['did'],r['tid']
        assert key not in seen
        seen.add(key)
    assert len(rows)==result['turns']
    for name,v in result['pairs'].items():
        new,base=name.split('-')
        assert counts(rows,new,base)==v['counts'],name
    return len(result['pairs'])


def main():
    comparisons=0
    current=EXPS/'e438_rowset_generation'
    mirror_dbs={r['db'] for ds in ('sparc','cosql') for r in read(current/f'panel_mirror_{ds}.json')}
    for ds in ('sparc','cosql'):
        raw=read(ROOT/'data'/ds/'train.json')
        ordered=[i for i,r in enumerate(raw) if r['interaction']]
        mirror=read(EXPS/('e147_train_mirror/mirror_ids.json' if ds=='sparc' else 'e326_cosql_train_mirror/dialog_ids_600.json'))
        fresh=read(current/f'panel_fresh_{ds}.json')
        assert not {r['db'] for r in fresh}&mirror_dbs
        assert not {r['did'] for r in fresh}&{ordered[i] for i in mirror}
        for r in read(current/f'panel_mirror_{ds}.json'):
            actual=raw[ordered[mirror[int(r['did'])]]]
            assert [t['utterance'] for t in actual['interaction']]==r['qs']
    for path in (current,EXPS/'e439_rowset_predicates',EXPS/'e440_list_memory',HERE):
        report=read(path/'report.json')
        for ds,sections in report['datasets'].items():
            for k,section in sections.items():
                comparisons+=verify_pairs(read(path/f'paired_{k}_{ds}.json'),section)
    for path in (EXPS/'e440_list_memory/confirmation',HERE/'previous_confirmation',HERE/'confirmation',HERE/'dialogue_confirmation'):
        rep=read(path/'report.json')
        for ds,s in rep['datasets'].items():
            if s['turns']:
                comparisons+=verify_pairs(read(path/f'paired_{ds}.json'),s)
    ex=[json.loads(line) for line in (HERE/'example_online.jsonl').read_text().splitlines()]
    assert [x['source_turn'] for x in ex]==[None,1,2,2]
    con=sqlite3.connect((ROOT/'data/cosql/database/company_employee/company_employee.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        actual=[con.execute(row['sql']).fetchall() for row in ex]
        assert [len(actual[i]) for i in (0,1,3)]==[8,8,8] and actual[2]==[(8,)] and actual[1]==actual[3]
    finally:
        con.close()
    # Replay summary counts must include every turn and never double-count a slot.
    all_report=read(HERE/'all_chains/report.json')
    for ds,n in [('sparc',1233),('cosql',2058)]:
        changed=read(HERE/'all_chains'/f'candidates_{ds}.json')
        assert sum(changed['reasons'].values())==n*7
        assert len({(r['did'],r['tid'],r['slot']) for r in changed['changes']})==len(changed['changes'])
        d=all_report[ds]['detail']
        assert all_report[ds]['coverage']['new_coverage']==sum(any(r['flags']['pool']) and not any(r['flags']['base']) for r in d)
    verified=dict(paired_comparisons= comparisons, fresh_panels_disjoint_from_mirror=True,
                  online_count=8,restored_list_source_turn=2,full_mirror_slots=7*(1233+2058))
    (HERE/'verification.json').write_text(json.dumps(verified,indent=2)+'\n')
    print(verified)


if __name__=='__main__':
    main()
