"""At the first eligible contextual dispute, regenerate the two slot suffixes."""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
from e478_generate import DATASETS, G, ROOT, WAVE, eligibility, hints, native, read, write
from mtsql.state.dialogue import TurnCommit
from reference_gate import contested_reference

ARMS=('control','current','balanced')
RUN_CACHE=HERE/'reference_cache'


class Cached(native.SingleCall):
    def chat(self,messages,max_tokens=4000,**kwargs):
        payload=messages
        if self.hint:
            payload=[*messages[:-1],dict(messages[-1],content=messages[-1]['content']+'\n\n'+self.hint)]
        kwargs.setdefault('think',self.cfg.think)
        length=len(self.tok.apply_chat_template(payload,tokenize=True,add_generation_prompt=True,
                                                 enable_thinking=kwargs['think']))
        budget=min(max_tokens,16384-length-128)
        key=G.request_key(payload,budget,dict(kwargs,endpoint=str(self.model.base_url)))
        prior=HERE/'requests'/self.ds/(key+'.json')
        if prior.exists():
            assert self.key is None
            self.key=key
            return read(prior)['text']
        return super().chat(messages,max_tokens,**kwargs)


def run(ds):
    from openai import OpenAI
    scope=read(HERE/f'ref_surface_{ds}.json')['first']
    data={}
    for d in native.archive(ds):
        if d['did'] not in scope:
            continue
        tid=scope[d['did']]
        prev=[c['pred_sql'] for c in d['turns'][tid-1]['arms']['independent']['chains']]
        current=d['turns'][tid]['arms']['independent']['chains']
        assert contested_reference(ds,d['db'],current[0]['question'],prev)
        if eligibility(ds,d['db'],[c['pred_sql'] for c in current]):
            data[d['did']]=d
    (HERE/'reference_dialogs').mkdir(exist_ok=True)
    (RUN_CACHE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    native.HERE=RUN_CACHE
    tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    configs={k:G.RunConfig.from_yaml(str(ROOT/f'src/runs/{native.gen.RUNS[ds][k]}/config.yaml')) for k in WAVE}
    drop=configs[WAVE[0]].demo_drop
    assert all(c.demo_drop==drop and c.history_mode=='response' for c in configs.values())
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    prompters={k:G.make_prompter(c) for k,c in configs.items()}
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
            for p in (8017,8018)]

    def work(item):
        did,d=item
        db=d['db']
        dest=HERE/'reference_dialogs'/f'{ds}-{did}.json'
        if dest.exists():return
        start=scope[did]
        raw=[t['arms']['independent']['chains'] for t in d['turns']]
        qs=[t[0]['question'] for t in raw]
        dialog=dict(database_id=db,interaction=[dict(utterance=s,query='') for s in qs])
        histories={a:{k:[TurnCommit(j,tr[k]['question'],tr[k]['pred_sql'],tr[k]['response'],tr[k]['sql_state'])
                         for j,tr in enumerate(raw[:start])] for k in WAVE}
                   for a in ARMS}
        out=[]
        for tid,candidates in enumerate(raw):
            native_sql=[c['pred_sql'] for c in candidates]
            row={a:dict(sqls=list(native_sql),keys={}) for a in ARMS}
            if tid>=start:
                previous=[c['pred_sql'] for c in raw[tid-1]]
                groups=eligibility(ds,db,native_sql) if tid==start else []
                for arm in ARMS:
                    notes=hints(ds,db,qs[tid],previous,native_sql,groups,arm) if groups else ('','')
                    for k,note in zip(WAVE,notes):
                        cfg=configs[k]
                        state=G.DialogueState(dialog_id=did,db_id=db,commits=list(histories[arm][k]))
                        model=models[(int(did)+k)%2]
                        client=Cached(model,tok,cfg,note,ds)
                        G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
                        G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
                        G.TR._TLS.excl=None
                        G._run_turn(cfg,client,prompters[k],state,int(did),dialog,tid)
                        assert client.key
                        commit=state.commits[-1]
                        histories[arm][k].append(commit)
                        row[arm]['sqls'][k]=commit.pred_sql
                        row[arm]['keys'][k]=client.key
            out.append(row)
        write(dest,dict(did=did,db=db,start=start,turns=out))
        print('DONE',ds,did,start,flush=True)

    write(HERE/f'reference_run_ids_{ds}.json',sorted(data))
    try:
        with ThreadPoolExecutor(16) as workers:
            list(workers.map(work,data.items()))
    finally:
        for model in models:model.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DATASETS)
    run(p.parse_args().dataset)
