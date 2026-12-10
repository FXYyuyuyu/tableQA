"""Closed-loop propagation on the prespecified 96 train conversations per set."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from generate import OUT,ROOT,SLOTS,G,gen,stream_transport,make_prompters,panel
from mtsql.state.sql_state import extract

class SameRequest(BaseException):
    pass

class Replay(gen.Client):
    def chat(self,messages,max_tokens=4000,**kwargs):
        kwargs.setdefault('think',self.cfg_think)
        n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs['think']))
        budget=min(max_tokens,16384-n-128)
        if G.request_key(messages,budget,kwargs)==self.reference_hash:raise SameRequest()
        return super().chat(messages,max_tokens=max_tokens,**kwargs)

def main(ds,output=OUT,select_panel=panel,arm='schema',assert_control=True):
    dest=output/('closed' if arm=='schema' else 'closed_control')/ds
    dest.mkdir(parents=True,exist_ok=True);stream_transport.H=dest.parent
    cfgs=[G.RunConfig.from_yaml(str(ROOT/'src/runs'/gen.RUNS[ds][k]/'config.yaml')) for k in SLOTS]
    assert all(c.history_mode=='response' and c.history_source=='predicted' and c.gen_mode in ('edit','chainrw') for c in cfgs)
    tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    prompts=dict(zip(SLOTS,make_prompters(cfgs)))
    assert cfgs[0].demo_drop==cfgs[1].demo_drop
    G.TR._DROP=set(json.loads((ROOT/cfgs[0].demo_drop).read_text())) if cfgs[0].demo_drop else set()
    ids=set(map(str,select_panel(ds,420 if ds=='sparc' else 600)))
    def one(d,k):
        did=d['did'];db=d['db'];i=int(did);path=dest/f'{did}-{k}.json'
        if path.exists():return
        cfg=cfgs[SLOTS.index(k)];old=[t['arms']['independent']['chains'][k] for t in d['turns']]
        first=json.loads((output/ds/f'{did}-{k}-{arm}.json').read_text())
        if assert_control:
            control=json.loads((output/ds/f'{did}-{k}-control.json').read_text())
            assert (control['sql'],control['response'])==(old[0]['pred_sql'],old[0]['response'])
        state=G.DialogueState(did,db)
        state.commit(0,first['q'],first['sql'],first['response'],extract(first['sql']))
        dlg=dict(database_id=db,interaction=[dict(utterance=t['question'],query='') for t in old])
        llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+(i+k//2)%2}/v1','EMPTY',think=cfg.think)
        c=Replay(llm,tok,did,{},{});c.cfg_think=cfg.think;c.valid_seed={}
        G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
        G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
        G.TR._TLS.excl=None
        out=[dict(sql=first['sql'],response=first['response'],source='first')]
        for j,ref in enumerate(old[1:],1):
            c.identity=f'{ds}:{i}:{j}:closed:{k}';c.last=[]
            refs=ref['requests'];c.reference_hash=refs[0]['prompt_sha256'] if len(refs)==1 else None
            try:
                tr=G._run_turn(cfg,c,prompts[k],state,i,dlg,j)
                sql,resp,source=tr['pred_sql'],tr['response'],'generated'
                assert c.last
            except SameRequest:
                assert len(state.commits)==j and not c.last and len(refs)==1
                sql,resp,source=ref['pred_sql'],ref['response'],'identical_request'
                state.commit(j,ref['question'],sql,resp,extract(sql))
            assert state.commits[-1].carried_text==resp and len(state.commits)==j+1
            out.append(dict(sql=sql,response=resp,source=source,requests=c.last))
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(did=did,db=db,slot=k,turns=out)));tmp.replace(path)
    with ThreadPoolExecutor(14) as pool:
        jobs=[]
        with (OUT.parent/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as fp:
            for d in map(json.loads,fp):
                if d['did'] in ids:jobs.extend(pool.submit(one,d,k) for k in SLOTS)
        assert len(jobs)==2*len(ids)
        for n,f in enumerate(as_completed(jobs),1):
            f.result()
            if n%32==0:print(ds,n,flush=True)
if __name__=='__main__':main(sys.argv[1])
