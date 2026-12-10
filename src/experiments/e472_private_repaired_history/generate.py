"""Replay each exposed private chain to the natural end with two matched histories."""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e471_repaired_consensus'))
from generate_trial import gen,G,Cached,TurnCommit,replace_sql,extract,stream_transport,ROOT

def read(path):
    return json.loads(path.read_text())

def digest(values):
    return hashlib.sha256(json.dumps(values,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


class Repair:
    def __init__(self):
        self.known=pickle.loads((H/'repair_inputs.pkl').read_bytes())
        self.lock=threading.Lock()
        self.service=subprocess.Popen([sys.executable,str(H/'repair_process.py')],stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,text=True,bufsize=1)

    def apply(self,ds,db,sql):
        with self.lock:
            key=(ds,db,sql)
            if key not in self.known:
                self.service.stdin.write(json.dumps([sql,db])+'\n')
                self.service.stdin.flush()
                self.known[key]=json.loads(self.service.stdout.readline())
            return self.known[key]

    def close(self):
        self.service.stdin.close()
        if self.service.wait()!=0:
            raise RuntimeError('candidate repair exit')

def corrected(commit, value):
    if commit.pred_sql==value:
        return commit
    return replace(commit,pred_sql=value,carried_text=replace_sql(commit.carried_text,value,commit.pred_sql),
                   sql_state=extract(value).to_dict())


def main(ds):
    stream_transport.H=H
    for name in ('requests','suffixes'):
        (H/name).mkdir(exist_ok=True)
    tasks=read(H/f'exposures_{ds}.json')
    selected={t['did'] for t in tasks}
    with (E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as src:
        source={d['did']:d for d in map(json.loads,src) if d['did'] in selected}
    tok,configs,prompts,dialogs=gen.setup(ds)
    drop=configs[0].demo_drop
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    repair=Repair()

    def generate(job):
        task,arm=job
        k,start,last,did,db=(task[n] for n in ('slot','start','last','did','db'))
        out=H/'suffixes'/f'{ds}-{did}-{k}-{arm}.json'
        if out.exists():return
        cfg=configs[k]
        assert cfg.model=='Qwen3-8B' and cfg.history_mode=='response'
        state=G.DialogueState(dialog_id=did,db_id=db)
        for turn in source[did]['turns'][:start+1]:
            tr=turn['arms']['independent']['chains'][k]
            c=TurnCommit(tr['turn_id'],tr['question'],tr['pred_sql'],tr['response'],tr['sql_state'])
            value=repair.apply(ds,db,c.pred_sql)
            assert (value!=c.pred_sql)==(c.turn_id==start)
            state.commits.append(corrected(c,value) if arm=='own' else c)
        model=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+(int(did)+k)%2}/v1',
                                'EMPTY',think=cfg.think,retries=1,backoff=0)
        model._client=model._client.with_options(max_retries=0,timeout=300)
        client=Cached(model,tok,did,{},{});client.valid_seed={};client.cfg_think=cfg.think
        client.request_dir=H/'requests';client.previous_requests=E/'e471_repaired_consensus'/'requests'
        G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
        G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
        G.TR._TLS.excl=None
        results=[]
        for tid in range(start+1,last+1):
            client.identity=f'{ds}:{did}:{tid}:{arm}:{k}';G.TR._TLS.cur_key=client.identity
            history=digest([dict(sql=c.pred_sql,text=c.carried_text) for c in state.commits])
            previous_sql=state.commits[-1].pred_sql
            tr=G._run_turn(cfg,client,prompts[k],state,int(did),dialogs[int(did)],tid)
            commit=state.commits[-1]
            assert commit.pred_sql==tr['pred_sql'] and tr['response'].strip()
            if arm=='own' and tid<last:
                state.commits[-1]=corrected(commit,repair.apply(ds,db,commit.pred_sql))
            results.append(dict(tid=tid,raw=tr['pred_sql'],committed=state.commits[-1].pred_sql,
                                previous=previous_sql,request=client.key,history_sha256=history))
        temp=out.with_suffix('.tmp')
        temp.write_text(json.dumps(results,ensure_ascii=False));temp.replace(out)

    try:
        jobs=[(t,a) for t in sorted(tasks,key=lambda t:t['start']-t['last']) for a in ('native','own')]
        with ThreadPoolExecutor(30) as pool:list(pool.map(generate,jobs))
    finally:
        repair.close()
    print('finished',ds,len(tasks),flush=True)

if __name__=='__main__':
    main(sys.argv[1])
