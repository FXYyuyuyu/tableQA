import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from common import *
sys.path.insert(0,str(EXPS/'e394_budget_audit'))
from measure import G,make_prompters
import generate_full as gen
import stream_transport


def main(ds):
    stream_transport.H=OUT
    cfg=G.RunConfig.from_yaml(str(ROOT/'src/runs'/gen.RUNS[ds][2]/'config.yaml'))
    tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    prompter=make_prompters([cfg])[0]
    assert cfg.gen_mode=='edit' and not cfg.think and cfg.history_source=='predicted'
    G.TR._DROP=set(read(ROOT/cfg.demo_drop)) if cfg.demo_drop else set()
    dest=OUT/'original'
    dest.mkdir(exist_ok=True)
    ids={d['did'] for d in read(OUT/'panel.json') if d['ds']==ds and d['split']=='test'}
    def one(d):
        did=d['did'];db=d['db'];i=int(did)
        path=dest/f'{ds}-{did}.json'
        if path.exists():
            return
        refs=[t['arms']['independent']['chains'][2] for t in d['turns']]
        dialog=dict(database_id=db,interaction=[dict(utterance=t['question'],query='') for t in refs])
        state=G.DialogueState(did,db)
        llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+i%2}/v1','EMPTY',think=False,retries=1)
        client=gen.Client(llm,tok,did,{},{});client.cfg_think=False;client.valid_seed={}
        G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
        G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
        G.TR._TLS.excl=None
        rows=[]
        for j,ref in enumerate(refs):
            client.last=[];client.identity=f'{ds}:{did}:{j}:fresh:2'
            tr=G._run_turn(cfg,client,prompter,state,i,dialog,j)
            rows.append(dict(sql=tr['pred_sql'],same_sql=tr['pred_sql']==ref['pred_sql'],
                             same_response=tr['response']==ref['response'],
                             same_request=[s.get('prompt_sha256') for s in client.last]==[s.get('prompt_sha256') for s in ref['requests']]))
        write(path,rows)
    with ThreadPoolExecutor(12) as workers, (ARCH/f'dialogs_{ds}.jsonl').open() as f:
        jobs=[workers.submit(one,d) for d in map(json.loads,f) if d['did'] in ids]
        for future in as_completed(jobs):
            future.result()
    print('complete',ds,len(jobs),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
