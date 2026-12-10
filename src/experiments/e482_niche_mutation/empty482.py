"""Run same-budget empty-result feedback for the two archived final-turn receivers."""
import argparse
from concurrent.futures import ThreadPoolExecutor

from common482 import DATASETS, HERE, RECEIVERS, ROOT, chains, make_empty_plan, read, snapshots, sqls, write
from terminal479 import G, TurnCommit, native

HINTS = (
    'An independently executed interpretation of the latest question returned zero rows on the '
    'source database. A zero-row answer can be correct. Resolve the request independently. '
    'Check whether a previous filter or a literal was carried forward without support in the '
    'user questions. Keep justified filters and your normal output format.',
    'An independently executed interpretation of the latest question returned zero rows on the '
    'source database. A zero-row answer can be correct. Resolve the request independently. '
    'Check whether the requested population, join path or value representation explains the '
    'empty output. Keep justified constraints and your normal output format.',
)


def configure(cfg,db):
    G.TR._TLS.exclude_db = db if cfg.retrieval_exclude_same_db else None
    G.TR._TLS.partition = tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
    G.TR._TLS.excl = None


def commit(trace):
    return TurnCommit(trace['turn_id'],trace['question'],trace['pred_sql'],trace['response'],trace['sql_state'])


def setup_slots(ds, slots):
    """Load only the prompters this experiment can actually call."""
    tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    cfgs={k:G.RunConfig.from_yaml(str(ROOT/f'src/runs/{native.gen.RUNS[ds][k]}/config.yaml'))
          for k in sorted(slots)}
    assert all(cfg.dataset==ds and cfg.model=='Qwen3-8B' and cfg.history_mode=='response'
               for cfg in cfgs.values())
    drops={cfg.demo_drop for cfg in cfgs.values()}
    assert len(drops)==1
    drop=drops.pop()
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    return tok,cfgs,{k:G.make_prompter(cfg) for k,cfg in cfgs.items()}


def generate(ds, workers):
    from openai import OpenAI
    plan = {r['did']:r for r in make_empty_plan(ds)}
    (HERE/'empty_dialogs').mkdir(exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    native.HERE = HERE
    tok,cfgs,prompters=setup_slots(ds,RECEIVERS)
    models = [OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
              for p in (8017,8018)]

    def work(d):
        did,db=d['did'],d['db']
        dst=HERE/'empty_dialogs'/f'{ds}-{did}.json'
        if dst.exists():
            return
        row=plan[did]
        native_turns=[chains(t) for t in d['turns']]
        tid=row['tid']
        dialog=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in native_turns])
        ordinary=sqls(native_turns[tid])
        output={}
        for mode in ('control','feedback'):
            pool=ordinary.copy()
            calls={}
            for k,hint in zip(RECEIVERS,HINTS):
                cfg=cfgs[k]
                hist=[commit(t[k]) for t in native_turns[:tid]]
                state=G.DialogueState(dialog_id=did,db_id=db,commits=hist)
                client=native.SingleCall(models[(int(did)+k)%2],tok,cfg,hint if mode=='feedback' else '',ds)
                configure(cfg,db)
                G._run_turn(cfg,client,prompters[k],state,int(did),dialog,tid)
                assert client.key and len(state.commits)==tid+1
                calls[k]=client.key
                pool[k]=state.commits[-1].pred_sql
            output[mode]=dict(sqls=pool,requests=calls)
        write(dst,dict(row,arms=output))
        print(ds,did,'complete',flush=True)

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work,(d for d in snapshots(ds) if d['did'] in plan)))
    finally:
        for model in models:
            model.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DATASETS)
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    generate(args.ds,args.workers)
