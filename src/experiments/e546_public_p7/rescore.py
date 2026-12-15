import json
import sys
n=int(sys.argv[1])
import score as s
from score import H,dev,read,execute,partial,full_views,shutil
branch=H/f'pass{n}'
s.base=['archive','gap_control','gap_horizontal','gap_public','gap_public_direct','gap_public_endorsed']
s.arms=s.base+['gap_control_direct','gap_control_endorsed','gap_horizontal_direct','gap_horizontal_endorsed']

def expand(ds,d):
    plan=read(branch/f'plan_dev_{ds}.json')
    for a in ['gap_control','gap_horizontal','gap_public']:
        for b in ('direct','endorsed'):
            name=a+'_'+b
            if name not in s.base:
                d['views'][name]=d['views'][a]
                d['outputs'][name]=list(d['outputs'][a])
            for i,r in enumerate(d['rows']):
                sites=[(int(t),v) for t,v in plan.get(r['did'],{}).get('sites',{}).items() if v['size'][0]>v['size'][1]][:n]
                m=dict(sites).get(r['tid'])
                if not m:continue
                sql=d['views'][name][1][i]['cands'][-1]['sql']
                status,key,_=execute(ds,r['db'],sql)
                if status not in ('ok','empty'):continue
                if b=='endorsed' and not any(execute(ds,r['db'],q)[1]==key for q in m['options']):continue
                d['outputs'][name][i]=sql
out=H/f'eval{n}'
out.mkdir(exist_ok=True)
shutil.copy2(H/('eval' if n==2 else 'eval2')/'work_cache.pkl',out/'work_cache.pkl')
dev.expand=expand
dev.BASE=['baseline','typed_select',*s.base]
s.score(out,candidate_views=partial(full_views,branch_dir=branch,arms=s.base),arms=s.arms,branch_dir=branch,reference='full',evaluator_transform=s.transform)
for ds in ('sparc','cosql'):
    rows=read(out/f'paired_dev_{ds}.json')
    index={(r["did"],r["tid"]):r["sql"] for r in rows}
    for r in rows:
        if r['tid']==0:continue
        path=branch/'dev'/ds/(r['did']+'.json')
        if not path.exists():continue
        for item in read(path)['turns']:
            if item['tid']!=r['tid']:continue
            for name in ['gap_public','gap_public_direct','gap_public_endorsed']:
                hint=item['arms'][name].get('hint')
                if hint:
                    assert json.loads(hint.split('\n')[-1])['previous_system_submission']==index[r['did'],r['tid']-1][name]
