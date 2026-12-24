"""Score the paired six-chain pools with the main selector, without arbitration."""
import json, pickle, sys
from pathlib import Path
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e521_official_receiver'))
from score521 import compact_selector,score
from score_dev520 import dev,read
base_views=dev.build_tables
out=H/'evaluation'
out.mkdir(exist_ok=True)
def views(rows,formal,ds,S,r4):
    raw=[]
    for row in rows:
        t=row['tid']
        if not t: turns=read(H/'shared'/ds/(row['did']+'.json'))
        cc=turns[t]['chains']
        assert len(cc)==6 and all((c['question'],c['db_id'],c['source_slot'])==(row['q'],row['db'],i) for i,c in enumerate(cc))
        raw.append([c['pred_sql'] or '' for c in cc])
        if not t:assert raw[-1]==[c['raw'] for c in row['cands'][:6]]
    dev.frozen_inputs=lambda ds,rows:{'shared':raw}
    shared=base_views(rows,formal,ds,S,r4)['shared']
    private=tuple([dict(r,cands=r['cands'][:6]) for r in tab] for tab in (rows,formal))
    for i,r in enumerate(rows):
        for k,sql in enumerate(raw[i]):
            if sql==r['cands'][k]['raw']:
                for a,b in zip(shared,private):
                    a[i]['cands'][k]=b[i]['cands'][k].copy()
    return dict(typed_select=(rows,formal),archive=(rows,formal),sixprivate=private,sixshared=shared)
def transform(src):
    return compact_selector(src).replace("mode not in ('control','pulse')","mode in ('baseline','typed_select','archive')")
for ds in ('sparc','cosql'):
    (H/f'plan_dev_{ds}.json').write_text('{}')
if not (out/'work_cache.pkl').exists():
    work={}
    for path in ['e556_supplement/qhistory_0','e552_scale/qall_0','e548b_public_context/eval3']:
        work.update(pickle.loads((E/path/'work_cache.pkl').read_bytes()))
    (out/'work_cache.pkl').write_bytes(pickle.dumps(work))
score(out,candidate_views=views,arms=['archive','sixprivate','sixshared'],branch_dir=H,reference='full',evaluator_transform=transform)
