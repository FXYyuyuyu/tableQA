import sys,json
from pathlib import Path
from collections import defaultdict,Counter
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e479_constraint_sharing'))
from common479 import groups,read,execute
for ds in ('sparc','cosql'):
    rows=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    scored=read(H/'eval0'/f'paired_dev_{ds}.json')
    grouped=defaultdict(list)
    stats=Counter()
    for r,m in zip(rows,scored):
        pool=[c['sql'] for c in r['cands'][:6]]
        top=groups(ds,r['db'],pool,range(6))
        sizes=[len(z) for z in top]
        status=[execute(ds,r['db'],pool[z[0]])[0] for z in top]
        grouped[r['did']].append(dict(t=r['tid'],sizes=sizes,status=status,six=m['labels']['six']['ts'],archive=m['labels']['archive']['ts']))
        if not r['tid']:stats[tuple(sizes[:2])]+=1
    print(ds,stats)
    for k,L in grouped.items():
        if all(x['archive'] for x in L)!=all(x['six'] for x in L):print(k,[x for x in L if x['six']!=x['archive']])
    (H/f'audit_{ds}.json').write_text(json.dumps(grouped))
