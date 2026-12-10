"""Run the two pure-reset histories through all affected dialogue suffixes."""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
from common482 import DATASETS, chains, read, snapshots, sqls, write
from empty482 import commit, native, setup_slots
from niche482 import call

ARMS=('control','reset')


def generate(ds,workers):
    from openai import OpenAI

    panel=read(HERE/f'plan_{ds}.json')['dialogues']
    out=HERE/'dialogs'
    out.mkdir(exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    plan={r['did']:r for r in panel if r['route'] and not (out/f"{ds}-{r['did']}.json").exists()}
    if not plan:
        return
    native.HERE=HERE
    slots={c['slot'] for r in plan.values() for c in r['route']['receivers']}
    tok,cfgs,prompts=setup_slots(ds,slots)
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
            for p in (8017,8018)]

    def work(d):
        did,db=d['did'],d['db']
        item=plan[did]
        start=item['tid']
        route=item['route']
        recipients=[r['slot'] for r in route['receivers']]
        raw=[chains(t) for t in d['turns']]
        assert len(raw)==item['length'] and db==item['db']
        source=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in raw])
        prefix={k:[commit(t[k]) for t in raw[:start]] for k in recipients}
        history={'control':prefix.copy(),'reset':{k:native.view(h,'x',route['donor']) for k,h in prefix.items()}}
        outputs=[]
        for tid in range(start,len(raw)):
            result={}
            for arm in ARMS:
                queries,requests=sqls(raw[tid]),{}
                for k in recipients:
                    h=history[arm][k]
                    history[arm][k],key=call(ds,did,db,tid,k,source,h,h,cfgs[k],prompts[k],tok,models)
                    requests[k]=key
                    queries[k]=history[arm][k][-1].pred_sql
                result[arm]=dict(sqls=queries,requests=requests)
            outputs.append(dict(tid=tid,arms=result))
        write(out/f'{ds}-{did}.json',dict(did=did,db=db,start=start,turns=outputs))
        print('DONE',ds,did,'suffix',len(outputs),'slots',len(recipients),flush=True)

    failures=[]
    try:
        with ThreadPoolExecutor(workers) as pool:
            running={pool.submit(work,d):d['did'] for d in snapshots(ds) if d['did'] in plan}
            assert len(running)==len(plan)
            for future in as_completed(running):
                try:
                    future.result()
                except Exception as exc:
                    failures.append((running[future],repr(exc)))
                    print('FAILED',ds,*failures[-1],flush=True)
    finally:
        for model in models:
            model.close()
    if failures:
        raise RuntimeError((ds,failures))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DATASETS)
    p.add_argument('--workers',type=int,default=15)
    args=p.parse_args()
    generate(args.ds,args.workers)
