"""Audit empty, strong and actionable first-wave populations on terminal follow-ups."""
from collections import Counter,defaultdict
from common479 import DATASETS,HERE,execute,groups,mirror,read,snapshots,write

CORE=(1,2,3,4,5)

for ds in DATASETS:
    known={(r['did'],r['tid']):r for r in mirror(ds)}
    cases={r['did']:r for r in read(HERE/f'terminal_cases_{ds}.json')}
    stats=defaultdict(Counter)
    for d in snapshots(ds):
        turn=d['turns'][-1]
        tid=turn['tid']
        if not tid:continue
        db=d['db']
        sqls=[c['pred_sql'] for c in turn['arms']['independent']['chains']]
        ranked=groups(ds,db,sqls,CORE)
        if not ranked:
            gate='no_executable'
        elif execute(ds,db,sqls[ranked[0][0]])[0]=='empty':
            gate='empty_leader'
        elif len(ranked[0])>=4:
            gate='strong'
        elif len(ranked)<2 or execute(ds,db,sqls[ranked[1][0]])[0]=='empty':
            gate='no_nonempty_runner'
        else:
            gate='eligible'
        assert (d['did'] in cases)==(gate=='eligible')
        r=known[d['did'],tid]
        dct=stats[gate]
        dct['turns']+=1
        dct['base_right']+=r['labels']['ts']
        dct['wrong_but_covered']+=not r['labels']['ts'] and any(r['correct'])
        dct['correct_runner_or_lead']+=bool(ranked and any(r['correct'][k] for g in ranked[:2] for k in g))
        if gate=='eligible':
            stats['lead_'+str(len(ranked[0]))]['turns']+=1
    write(HERE/f'terminal_surface_{ds}.json',stats)
    print(ds,stats,flush=True)
