"""Trace correct new candidates, corrupted candidates, and whole-dialogue flips."""
from collections import Counter,defaultdict

from run542 import HERE, read, write
from units import execute

def run(ds):
    file=HERE/f'rows_{ds}.json'
    rows=read(file)
    grouped=defaultdict(list)
    for r in rows:grouped[r['did']].append(r)
    study={}
    for arm in ('history','current','hybrid'):
        details=[]
        counts=Counter()
        for did,rs in grouped.items():
            trace=read(HERE/'rollouts'/ds/f'{did}.json')
            all_a=all(r['arms'][arm]['label']['ts'] for r in rs)
            all_b=all(r['arms']['private']['label']['ts'] for r in rs)
            for r in rs:
                a,b=(r['arms'][k] for k in (arm,'private'))
                if a['ok'][-1]==b['ok'][-1] and a['label']['ts']==b['label']['ts']:
                    continue
                tid=r['tid']
                node=trace[tid]['L'][arm]
                sigs=[execute(ds,r['db'],sql)[1] for sql in a['slots']]
                new_behavior=sigs[-1] is not None and sigs[-1] not in sigs[:2]
                if a['ok'][-1] and not b['ok'][-1]:
                    counts['receiver_gains']+=1
                    counts['receiver_gain_new_execution_cluster']+=new_behavior
                    counts['receiver_gain_after_first_error']+=any(not p['arms']['private']['label']['ts'] for p in rs[:tid])
                    counts['receiver_gain_input_used_prior_turn_unit']+=any(z['provenance']['turn']<tid for z in node['received'])
                details.append(dict(did=did,tid=tid,db=r['db'],question=r['q'],receiver_before=b['ok'][-1],
                     receiver_after=a['ok'][-1],receiver_sql_before=b['slots'][-1],receiver_sql_after=a['slots'][-1],
                     pool_before=b['ok'],pool_after=a['ok'],selected_before=b['label']['ts'],
                     selected_after=a['label']['ts'],dialogue_before=all_b,dialogue_after=all_a,
                     selected_sql_before=b['chosen'],selected_sql_after=a['chosen'],
                     new_execution_cluster=new_behavior,received=node['received'],consumed=node['consumed']))
        study[arm]=dict(counts=counts,events=details)
    write(HERE/f'diagnostic_{ds}.json',study)

if __name__=='__main__':
    for ds in ('sparc','cosql'):
        if (HERE/f'rows_{ds}.json').exists():
            run(ds)
