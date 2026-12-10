from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
H=Path(__file__).resolve().parent
E=H.parent
DS=sys.argv[1]
sys.path.insert(0,str(E/'e471_repaired_consensus'))
from score_trial import read,write,score_job,comparison,paired_counts


def pair(vals):
    return [sum(a>b for a,b in vals),sum(a<b for a,b in vals)]


def main(ds):
    subset=read(H/f'pool_{ds}.json')
    new={(r['did'],r['tid']):r for r in subset}
    cal=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
    table=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canon=read(E/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    jobs={('train',ds,r['db'],s,r['gold']) for r in subset for v in r['arms'].values()
          for s in [v['chosen'],*v['slots']]}
    with ProcessPoolExecutor(8) as workers:
        scores=dict(workers.map(score_job,sorted(jobs),chunksize=2))
    rows=[]
    for m,c,canonical in zip(table,cal,canon):
        key=(m['did'],m['tid'])
        assert key==(c['did'],c['tid'])==(canonical['did'],canonical['tid'])
        r=new.get(key)
        if r:
            def label(s):return scores['train',ds,r['db'],s,r['gold']]
            r['labels']={a:label(v['chosen']) for a,v in r['arms'].items()}
            r['flags']={a:[label(s)['ts'] for s in v['slots']] for a,v in r['arms'].items()}
            assert r['labels']['archive']==c['base'] and r['flags']['archive']==c['flags']
        else:
            arms=('archive','native','own')
            r=dict(did=key[0],tid=key[1],db=m['db'],affected=[],
                   labels={a:c['base'] for a in arms},flags={a:c['flags'] for a in arms})
        rows.append(r)
    tasks=read(H/f'exposures_{ds}.json')
    report=dict(dialogues=len({r['did'] for r in rows}),turns=len(rows),
                exposed_dialogues=len({t['did'] for t in tasks}),exposed_slots=len(tasks),
                generated_chain_turns=sum(t['last']-t['start'] for t in tasks),
                generated_turns=sum(bool(r['affected']) for r in rows),comparisons={})
    for a,b in [('own','native'),('native','archive')]:
        result=comparison(rows,a,b)
        pairs=paired_counts(rows,a,b)
        result['counts']=pairs
        result['changed_slots_ts']=pair([(r['flags'][a][k],r['flags'][b][k]) for r in rows for k in r['affected']])
        result['coverage']=pair([(any(r['flags'][a]),any(r['flags'][b])) for r in rows])
        result['absolute_covered']=sum(any(r['flags'][a]) for r in rows)
        result['changed_sql_turns']=sum(r['arms'][a]['chosen']!=r['arms'][b]['chosen'] for r in subset)
        result['turn_cases']=[(r['did'],r['tid'],r['db'],int(r['labels'][a]['ts'])-int(r['labels'][b]['ts'])) for r in rows if r['labels'][a]['ts']!=r['labels'][b]['ts']]
        report['comparisons'][a+'-'+b]=result
    write(H/f'paired_{ds}.json',subset)
    write(H/f'report_{ds}.json',report)


if __name__=='__main__':
    main(DS)
