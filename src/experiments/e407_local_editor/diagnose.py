from collections import Counter
from common import *


def main():
    panel=read(OUT/'panel.json')
    out={}
    for ds in SETS:
        gold={(r['did'],r['tid']):r['gold'] for r in read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
        pairs={(r['did'],r['tid']):r for r in read(OUT/f'paired_{ds}.json')}
        summary=Counter()
        examples=[]
        for d in panel:
            if d['ds']!=ds or d['split']!='test':
                continue
            seq=read(OUT/'trajectories'/f"{ds}-{d['did']}-local.json")
            for j,(t,x) in enumerate(zip(d['turns'],seq)):
                key=d['did'],j
                row=pairs[key]
                arms=row['arms']
                base,seed,local=(arms[a] for a in ('base','copy','local'))
                absent=not base['coverage']
                near=action(t['seed'],gold[key]) in ('filter','projection')
                summary['uncovered']+=absent
                summary['uncovered_seed_near']+=absent and near
                summary['uncovered_seed_near_edited']+=absent and near and x['reason']=='edit'
                summary['uncovered_seed_near_fixed']+=absent and near and local['slot']['ts']
                summary['seed_correct_to_wrong']+=seed['slot']['ts'] and not local['slot']['ts']
                summary['seed_wrong_to_correct']+=local['slot']['ts'] and not seed['slot']['ts']
                if local['labels']['ts']!=seed['labels']['ts'] or local['coverage']!=base['coverage'] or (
                        absent and near and x['reason']=='edit'):
                    examples.append(dict(did=d['did'],db=d['db'],j=j,q=t['q'],seed=t['seed'],edit=x,
                                         reference=gold[key],base=base,copy=seed,local=local))
        out[ds]=dict(counts=summary,events=examples)
    write(OUT/'diagnosis.json',out)


if __name__=='__main__':
    main()
