import sys,shutil,json
from pathlib import Path
from functools import partial
H=Path(__file__).resolve().parent
E=H.parent
sys.path[:0]=[str(E/'e520_fixed_receiver'),str(E/'e476_evolutionary_chains')]
from full_stack520 import full_views
from score_dev520 import score,dev,read
from policy import execute
base=['archive']+[g+'_'+a for g in ['gap','strong'] for a in ['control','old','horizontal','public']]
arms=base+[a+'_'+b for a in base[1:] for b in ['direct','endorsed']]
def expand(ds,d):
    plan=read(H/f'plan_dev_{ds}.json')
    for a in base[1:]:
        for b in ('direct','endorsed'):
            name=a+'_'+b
            d['views'][name]=d['views'][a]
            out=d['outputs'][name]=list(d['outputs'][a])
            for i,r in enumerate(d['rows']):
                sites=plan.get(r['did'],{}).get('sites',{})
                first=next((int(t) for t,m in sites.items() if (m['size'][0]>m['size'][1] if a.startswith('gap') else m['size'][1]>=2)),None)
                if r['tid']!=first:continue
                s=d['views'][a][1][i]['cands'][-1]['sql']
                status,key,_=execute(ds,r['db'],s)
                if status not in ('ok','empty'):continue
                if b=='endorsed' and not any(execute(ds,r['db'],sql)[1]==key for sql in sites[str(first)]['options']):continue
                out[i]=s

def transform(src):
    marker="            for mode,out in d['outputs'].items():"
    assert src.count(marker)==1
    return src.replace(marker,"            expand(ds,d)\n"+marker).replace("for mode in MODES:", "for mode in BASE:").replace("for m in MODES[1:]", "for m in BASE[1:]")
if __name__=='__main__':
    for ds in ['sparc','cosql']:
        assert set(read(H/f'plan_dev_{ds}.json'))=={p.stem for p in (H/'dev'/ds).glob('*.json')}
    output=H/'eval'
    output.mkdir(exist_ok=True)
    if not (output/'work_cache.pkl').exists():shutil.copy2(E/'e521_official_receiver/eval7/work_cache.pkl',output/'work_cache.pkl')
    dev.expand=expand
    dev.BASE=['baseline','typed_select',*base]
    score(output,candidate_views=partial(full_views,branch_dir=H,arms=base),arms=arms,branch_dir=H,reference='full',evaluator_transform=transform)
