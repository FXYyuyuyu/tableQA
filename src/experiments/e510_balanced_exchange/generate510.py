"""Test split inheritance on a first-turn disagreement and regenerate both suffixes."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
OLD=next(HERE.parent.glob('e509_*'))
sys.path.insert(0,str(OLD))
from swap509 import rank,call,chains,commit,native,setup_slots,snapshots,OpenAI
from common482 import mirror,groups,execute,write,read

def plan(ds):
    excluded={p.stem.split('-',1)[-1] for p in OLD.glob(f'{ds}-*.json')}
    possible=[]
    for r in mirror(ds):
        if r['tid'] or str(r['did']) in excluded:continue
        gs=groups(ds,r['db'],r['sqls'])
        if len(gs)<2 or len(gs[0])<2 or len(gs[0])<=len(gs[1]):continue
        head=gs[0]
        if execute(ds,r['db'],r['sqls'][head[0]])[0]!='ok':continue
        if execute(ds,r['db'],r['selected'])[1]!=execute(ds,r['db'],r['sqls'][head[0]])[1]:continue
        runner=next((g for g in gs[1:] if execute(ds,r['db'],r['sqls'][g[0]])[0]=='ok'),None)
        if not runner:continue
        # Preserve the first head representative. Move one redundant member and one dissenter.
        pair=[min(group,key=lambda k:rank(510,ds,r['did'],k)) for group in (head[1:],runner)]
        possible.append(dict(did=str(r['did']),pair=pair,anchor=r['selected'],votes=[len(head),len(runner)]))
    available={str(d['did']) for d in snapshots(ds) if len(d['turns'])>1}
    possible=sorted((r for r in possible if r['did'] in available),key=lambda r:rank(510,ds,r['did']))
    write(HERE/f'plan_{ds}.json',dict(eligible=len(possible),panel=possible[:24]))
    return {r['did']:r for r in possible[:24]}

def run(ds):
    panel=plan(ds);native.HERE=HERE
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    tok,cfgs,prompts=setup_slots(ds,{k for p in panel.values() for k in p['pair']})
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=600,max_retries=2) for p in (8017,8018)]
    docs=[d for d in snapshots(ds) if str(d['did']) in panel]
    def work(args):
        d,leg=args;did=str(d['did']);p=panel[did];db=d['db']
        dst=HERE/f'{ds}-{did}-{leg}.json'
        if dst.exists():return
        turns=[chains(t) for t in d['turns']]
        h,l=p['pair'];k=h if leg.startswith('head') else l
        hist=[commit(turns[0][k])]
        if leg=='head_node':hist=[commit(turns[0][l])]
        if leg=='low_node':hist=[commit(turns[0][h])]
        if leg=='low_reset':hist=native.view(hist,'x',p['anchor'])
        dialog=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in turns])
        sqls=[]
        for tid in range(1,len(turns)):
            hist,key=call(ds,did,db,tid,k,dialog,hist,hist,cfgs[k],prompts[k],tok,models)
            sqls.append(hist[-1].pred_sql)
        native.dump(dst,dict(did=did,db=db,slot=k,sqls=sqls))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(work,((d,leg) for d in docs for leg in ('head_control','low_control','head_node','low_reset','low_node'))))
    for m in models:m.close()
if __name__=='__main__':run(sys.argv[1])
