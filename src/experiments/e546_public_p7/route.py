"""Post-hoc routing of whole first-fork trajectories from observable prefix only."""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e476_evolutionary_chains'))
from policy import execute

def read(p):return json.loads(p.read_text())
for ds in ['sparc','cosql']:
    private={(r['did'],r['tid']):r['cands'][6]['raw'] for r in read(H.parent/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')}
    pub={(r['did'],r['tid']):r['sql'] for r in read(H.parent/'e422_observed_exclusion'/f'paired_dev_{ds}.json')}
    plan=read(H/f'plan_dev_{ds}.json')
    route={}
    for did,d in plan.items():
        first=next((int(t) for t,v in d['sites'].items() if v['size'][1]>=2),None)
        if first is None:continue
        k=did,first-1
        x,y=[execute(ds,d['db'],s)[1] for s in [private[k],pub[k]]]
        route[did]=dict(tid=first,conflict=y is not None and x!=y)
    (H/f'route_{ds}.json').write_text(json.dumps(route,indent=2))
