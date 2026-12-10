from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import copy,hashlib,json,sys,threading
SUBMISSION = '--submission' in sys.argv
from census import H,E,ROOT,read,write
sys.path.insert(0,str(E/'e392_history_factorial'))
import generate_full as gen
from history import replace_sql
from mtsql.state.dialogue import TurnCommit
from mtsql.state.sql_state import extract
import stream_transport
stream_transport.H=H
G=gen.G
LOCKS=[threading.Lock() for _ in range(97)]
class Cached(gen.Client):
    def chat(self,messages,max_tokens=4000,**kwargs):
        kwargs.setdefault('think',self.cfg_think)
        n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs['think']))
        budget=min(max_tokens,16384-n-128)
        key=G.request_key(messages,budget,kwargs)
        path=getattr(self,'request_dir',H/'requests')/(key+'.json')
        previous=getattr(self,'previous_requests',None)
        if previous is not None and (previous/path.name).is_file():
            path=previous/path.name
        with LOCKS[int(key[:4],16)%len(LOCKS)]:
            if not path.exists():
                self.last=[];answer=self.call(messages,max_tokens,kwargs,'sql')
                write(path,dict(answer=answer,meta=self.last,model='Qwen3-8B'))
        self.key=key
        return read(path)['answer']
def main(submission=False):
    prefix='semantic_' if submission else ''
    slot_dir=prefix+'slots'
    for name in ('requests',slot_dir):(H/name).mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        panel=read(H/f'{prefix}panel_{ds}.json');src={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        tok,cfgs,prompts,dialogs=gen.setup(ds)
        drops={cfg.demo_drop for cfg in cfgs};assert len(drops)==1
        drop=drops.pop();G.TR._DROP=set(read(ROOT/drop)) if drop else set()
        def slot(task):
            d,k=task;did=d['did'];db=d['db'];path=H/slot_dir/f'{ds}-{did}-{k}.json'
            if path.exists():return
            t=src[did]['turns'][0]['arms']['independent']['chains'][k]
            old=TurnCommit(0,t['question'],t['pred_sql'],t['response'],t['sql_state']);raw=old.pred_sql
            sqls={a:vs[k] for a,vs in d['arms'].items()};group=d['fixed']
            sqls['minor_only']=d['arms']['gated'][k] if len(group)>=4 and k not in group else raw
            # Retain the original reasoning text. On the no-change path check formatting explicitly.
            assert replace_sql(old.carried_text,raw,raw).strip()==old.carried_text.strip() or old.carried_text.rstrip().endswith(raw.strip())
            c=cfgs[k];assert c.history_mode=='response' and c.model=='Qwen3-8B'
            dialog=dialogs[int(did)];assert dialog['database_id']==db and len(dialog['interaction'])==2
            G.TR._TLS.exclude_db=db if c.retrieval_exclude_same_db else None
            G.TR._TLS.partition=tuple(map(int,c.retrieval_partition.split('/'))) if c.retrieval_partition else None;G.TR._TLS.excl=None
            llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+(int(did)+k)%2}/v1','EMPTY',think=c.think,retries=1,backoff=0)
            llm._client=llm._client.with_options(max_retries=0,timeout=300)
            client=Cached(llm,tok,did,{},{});client.valid_seed={};client.cfg_think=c.think
            output={};traces={}
            for s in dict.fromkeys(sqls.values()):
                if len(set(sqls.values()))==1:
                    pred=src[did]['turns'][1]['arms']['independent']['chains'][k]['pred_sql'];key=None
                else:
                    st=G.DialogueState(dialog_id=did,db_id=db)
                    st.commits=[old if s==raw else replace(old,pred_sql=s,carried_text=replace_sql(old.carried_text,s,raw),sql_state=extract(s).to_dict())]
                    client.identity=f'{ds}:{did}:1:trial:{k}';G.TR._TLS.cur_key=client.identity
                    tr=G._run_turn(c,client,prompts[k],st,int(did),dialog,1)
                    pred=tr['pred_sql'];key=client.key
                traces[s]=dict(sql=pred,key=key)
            for a,s in sqls.items():output[a]=dict(history=s,**traces[s])
            write(path,output)
        with ThreadPoolExecutor(24) as pool:list(pool.map(slot,[(r,k) for r in panel for k in range(7)]))
        print(ds,len(panel),flush=True)
if __name__=='__main__':main(submission=SUBMISSION)
