from collections import defaultdict
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'e418_exclusion'))
from score import summarize
from run import OUT as PRIOR, rows, read, write

from exclusion_sql import parse_exclusion, has_value_filter


def is_filtered(sql):
    parsed = parse_exclusion(sql)
    return bool(parsed and has_value_filter(parsed[3]))


def main():
    report={}
    for split in ('train','dev'):
        report[split]={}
        for ds in ('sparc','cosql'):
            cases=read(PRIOR/f'cases_{split}_{ds}.json')
            chosen={(r['did'],r['tid']):r for r in cases if is_filtered(r['sql'])}
            other={(r['did'],r['tid']):r for r in cases if (r['did'],r['tid']) not in chosen}
            groups=defaultdict(list)
            for r in rows(split,ds):
                groups[r['did']].append(r)
            score=summarize(groups,chosen,'difference')
            detail=dict(changed=len(chosen),metrics=score,complement=summarize(groups,other,'difference'))
            report[split][ds]=detail
            gated=[]
            for g in groups.values():
                for r in g:
                    event=chosen.get((r['did'],r['tid']))
                    s=event['predictions']['difference'] if event else r['sql']
                    lab=event['scores']['difference'] if event else r['labels']
                    gated.append(dict(did=r['did'],tid=r['tid'],db=r['db'],changed=bool(event),sql=s,before=r['labels'],after=lab))
            write(OUT/f'paired_{split}_{ds}.json',gated)
            print(split,ds,len(chosen),score['score'],score['counts'],flush=True)
    write(OUT/'report.json',report)


if __name__=='__main__':
    main()
