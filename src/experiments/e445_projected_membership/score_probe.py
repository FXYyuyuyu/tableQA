import json
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import trial,comparison
read,write=trial.di.read,trial.di.write

def main():
    tests=read(HERE/'probe_cases.json')
    base=EXPS/'e442_evidence_delta'
    report={}
    for ds in ('sparc','cosql'):
        gold={(r['did'],r['tid']):r['gold'] for r in read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
        changes={}
        for t in tests:
            if t['ds']!=ds:
                continue
            c=t['case']
            k=c['did'],c['tid']
            ref=gold[k] if t['split']!='fresh' else read(ROOT/'data'/ds/'train.json')[k[0]]['interaction'][k[1]]['query']
            t['labels']={m:trial.labels(('train',ds,c['db'],c[m],ref))[1] for m in ('before','proposal')}
            if t['split']=='trace' and t['accepted']:
                changes[k]=c
        for d in read(HERE/f'panel_mirror_{ds}.json'):
            f=HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json"
            rows=read(f)
            for r in rows:
                sql=r['arms']['shared']['sql']
                if change:=changes.get((d['did'],r['tid'])):
                    assert change['before']==sql
                    sql=change['proposal']
                r['arms']['probe']=dict(sql=sql)
            write(f,rows)
    if os.environ.get('PROBE_STAGE')=='prepare':
        return
    # Replay in a clean process before calling this scoring stage.
    for ds in ('sparc','cosql'):
        originals={(r['did'],r['tid']):r for r in read(base/f'paired_pool_{ds}.json')}
        rows=read(HERE/f'pool_{ds}.json')
        for r in rows:
            orig=originals[r['did'],r['tid']]
            assert orig['arms']['shared']['sql']==r['arms']['shared']['sql'] and orig['arms']['archive']['sql']==r['arms']['archive']['sql']
            r['labels']={a:trial.labels(('train',ds,r['db'],s['sql'],r['gold']))[1] if s['sql']!=r['arms']['shared']['sql'] else orig['labels']['shared'] for a,s in r['arms'].items()}
        report[ds]={f'{a}-{b}':comparison(rows,a,b) for a,b in [('probe','shared'),('probe','archive'),('option','shared')]}
        write(HERE/f'paired_trace_{ds}.json',rows)
    write(HERE/'probe_scored.json',tests)
    write(HERE/'trace_report.json',report)
if __name__=='__main__':
    main()
