import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def diagnosis(ds):
    folder=HERE/ds
    labels={(r['did'],r['tid']):r['flags'] for r in read(HERE.parent/f'e448_cluster_scores/calibration_{ds}.json')}
    rows=read(folder/'gate_rows.json')
    counts={}
    for name,events in [('P1_P6_split',rows),('P3_agrees',[r for r in rows if r['joined'] is not None]),
                        ('distinct_plan_agrees',[r for r in rows if r['distinct']])]:
        c=Counter()
        for r in events:
            flags=labels[r['did'],r['tid']]
            c['turns']+=1
            c['both_options_wrong']+=not (flags[0] or flags[5])
            if r['joined'] is not None:
                c['supported_option_correct']+=flags[r['joined']]
                c['singleton_correct']+=flags[5-r['joined']]
                c['P3_correct']+=flags[2]
                c['both_supporters_wrong']+=not (flags[r['joined']] or flags[2])
        counts[name]=c
    (folder/'diagnosis.json').write_text(json.dumps(counts,indent=2))
    return counts
if __name__=='__main__':
    for ds in ('sparc','cosql'):print(ds,diagnosis(ds))
