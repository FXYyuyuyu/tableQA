import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=next(HERE.parent.glob('e510_*'))
sys.path.insert(0,str(OLD))
import generate510 as g
from concurrent.futures import ThreadPoolExecutor

past=next(HERE.parent.glob('e511_*'))

def plan(ds):
    exclude={r['did'] for r in g.read(OLD/f'plan_{ds}.json')['panel']}
    exclude.update(r['did'] for r in g.read(past/f'plan_{ds}.json'))
    exclude.update(p.stem.split('-',1)[-1] for p in g.OLD.glob(f'{ds}-*.json'))
    valid={d['did'] for d in g.snapshots(ds) if len(d['turns'])>=2}
    ps=[]
    for r in g.mirror(ds):
        did=r['did'];db=r['db']
        if r['tid'] or did in exclude or did not in valid:continue
        gs=g.groups(ds,db,r['sqls'])
        if len(gs)<2 or len(gs[0])<=len(gs[1]):continue
        head=gs[0]
        if g.execute(ds,db,r['sqls'][head[0]])[0]!='ok' or g.execute(ds,db,r['selected'])[1]!=g.execute(ds,db,r['sqls'][head[0]])[1]:continue
        runner=next((z for z in gs[1:] if g.execute(ds,db,r['sqls'][z[0]])[0]=='ok'),None)
        if not runner:continue
        pair=[min(group,key=lambda k:g.rank(510,ds,did,k)) for group in (head[1:],runner)]
        ps.append(dict(did=did,pair=pair))
    ps.sort(key=lambda p:g.rank(512,ds,p['did']))
    g.write(HERE/f'plan_{ds}.json',ps[:48])
    return {p['did']:p for p in ps[:48]}
def run(ds):
    ps=plan(ds);g.native.HERE=HERE
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    tok,cfg,prompts=g.setup_slots(ds,{p['pair'][0] for p in ps.values()})
    models=[g.OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=600,max_retries=2) for p in (8017,8018)]
    docs=[d for d in g.snapshots(ds) if d['did'] in ps]
    def work(args):
        d,a=args;did=d['did'];db=d['db'];h,l=ps[did]['pair'];dst=HERE/f'{ds}-{did}-{a}.json'
        if dst.exists():return
        ts=[g.chains(t) for t in d['turns']]
        hist=[g.commit(ts[0][l if a=='reverse' else h])]
        dialog=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in ts])
        sqls=[]
        for t in range(1,len(ts)):
            hist,_=g.call(ds,did,db,t,h,dialog,hist,hist,cfg[h],prompts[h],tok,models)
            sqls.append(hist[-1].pred_sql)
        g.native.dump(dst,dict(did=did,db=db,sqls=sqls))
    with ThreadPoolExecutor(16) as ex:list(ex.map(work,((d,a) for d in docs for a in ('reverse','control'))))
    for m in models:m.close()
if __name__=='__main__':run(sys.argv[1])
