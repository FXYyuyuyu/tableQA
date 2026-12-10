from collections import Counter
from e477_common import DATASETS, EXPS, HERE, read, write
from components_v2 import plan_v2

for ds in DATASETS:
    rows=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    slots=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    found={}
    for i,(r,c) in enumerate(zip(rows[:-1],slots)):
        if rows[i+1]['did']==r['did']:
            out=plan_v2(ds,r['db'],c['sqls'])
            if out:
                found[f"{r['did']}:{r['tid']+1}"]=out
    write(HERE/f'v2_routes_{ds}.json',found)
    print(ds,len(found),Counter(p for a in found.values() for v in a.values() for p in v['parts']))
