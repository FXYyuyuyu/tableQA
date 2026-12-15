from pathlib import Path
import json,sys,shutil
from functools import lru_cache
H=Path(__file__).resolve().parent
E=H.parent
n=int(sys.argv[1])
simple='short' in sys.argv
gate='gate' in sys.argv
sys.path.insert(0,str(E/'e521_official_receiver'))
from score521 import compact_selector,score
from score_dev520 import read
arms=['archive','six']+(['question','public','flat','delta','witness','wide_question','wide_witness'] if n else [])
if gate:arms=['archive','six','delta','witness']
if simple:arms=['archive','six','legacy','minimal']
out=H/(f'simple{n}' if simple else f'eval{n}')
if gate:out=H/f'gate{n}'
out.mkdir(exist_ok=True)
for ds in ('sparc','cosql'):
    (H/f'plan_dev_{ds}.json').write_text('{}')
def views(rows,formal,ds,S,r4):
    from uncast import uncast
    @lru_cache(None)
    def prep(sql,db):
        rep=S.rep(sql,db)
        core=uncast(r4.get((rep,db),rep))
        _,(proxy,hit)=S._prep_one((sql,db))
        return dict(raw=sql,sql=proxy,r4=hit,slot=6),dict(raw=rep,sql=core,r4=(rep,db) in r4,slot=6)
    v=dict(typed_select=(rows,formal),archive=(rows,formal))
    calls=read(H/(f'short{n}_{ds}.json' if simple else f'calls{n}_{ds}.json')) if n else {}
    if gate:calls=read(H/f'conditional{n}_{ds}.json')
    extra=read(H/f'extra_{ds}.json') if n else {}
    assert not set(calls)&set(extra)
    for arm in arms[1:]:
        v[arm]=([],[])
        for r,f in zip(rows,formal):
            key=f"{r['did']}.{r['tid']}"
            new=None
            item=None
            if arm!='six' and key in calls:
                item=calls[key][arm if arm in calls[key] else arm.removeprefix('wide_')]
            elif arm.startswith('wide_') and key in extra:
                item=extra[key]
            if item is not None:
                sql=item['sql'] or ''
                new=prep(sql,r['db']) if sql!=r['cands'][6]['raw'] else (r['cands'][6],f['cands'][6])
            for i,x in enumerate((r,f)):
                v[arm][i].append(dict(x,cands=x['cands'][:6]+([new[i]] if new else [])))
    return v
def transform(src):
    return compact_selector(src).replace("mode not in ('control','pulse')", "mode in ('baseline','typed_select','archive')")
if not (out/'work_cache.pkl').exists():
    path=H/f'eval{n-1}' if n else E/'e521_official_receiver/eval6'
    if gate:path=H/f'gate{n-1}' if n>1 else H/'eval3'
    if simple:path=H/f'simple{n-1}' if n>1 else H/'eval1'
    shutil.copy2(path/'work_cache.pkl',out/'work_cache.pkl')
score(out,candidate_views=views,arms=arms,branch_dir=H,reference='full',evaluator_transform=transform)
for ds in ['sparc','cosql']:
    rows=read(out/f'paired_dev_{ds}.json')
    if n:
        ref=read(H/'eval0'/f'paired_dev_{ds}.json')
        assert all(a['sql']['six']==b['sql']['six'] for a,b in zip(ref,rows))
    pure={f"{r['did']}.{r['tid']}":{a:r['sql'][a] for a in arms[1:]} for r in rows}
    (out/f'public_{ds}.json').write_text(json.dumps(pure))
