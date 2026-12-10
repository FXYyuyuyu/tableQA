from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from generate_trial import Cached,G,gen,TurnCommit,replace_sql,extract,H,E,ROOT,read,write,json
def main():
    (H/'forks').mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        cases=read(H/f'exposure_{ds}.json')['cases']
        source={d['did']:d for d in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()) if any(c['did']==d['did'] for c in cases)}
        tok,cfgs,pps,dialogs=gen.setup(ds)
        drop=cfgs[0].demo_drop;G.TR._DROP=set(read(ROOT/drop)) if drop else set()
        def slot(args):
            c,n=args;did=c['did'];db=c['db'];k=c['slots'][n];j=c['j']
            dst=H/'forks'/f'{ds}-{did}-{k}.json'
            if dst.exists():return
            cfg=cfgs[k];d=dialogs[int(did)]
            tr=[t['arms']['gated_sql_prev']['chains'][k] for t in source[did]['turns'][:j+1]]
            hist=[TurnCommit(u['turn_id'],u['question'],u['pred_sql'],u['response'],u['sql_state']) for u in tr]
            llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+(int(did)+k)%2}/v1','EMPTY',think=cfg.think,retries=1,backoff=0)
            llm._client=llm._client.with_options(max_retries=0,timeout=300)
            client=Cached(llm,tok,did,{},{});client.cfg_think=cfg.think;client.valid_seed={}
            G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
            G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None;G.TR._TLS.excl=None
            output={}
            for a in ('before','after'):
                s=c[a][n];old=hist[-1];st=G.DialogueState(dialog_id=did,db_id=db)
                st.commits=hist[:-1]+[old if old.pred_sql==s else replace(old,pred_sql=s,carried_text=replace_sql(old.carried_text,s,old.pred_sql),sql_state=extract(s).to_dict())]
                client.identity=f'{ds}:{did}:{j+1}:fork:{k}';G.TR._TLS.cur_key=client.identity
                record=G._run_turn(cfg,client,pps[k],st,int(did),d,j+1)
                output[a]=dict(sql=record['pred_sql'],history=s,request=client.key)
            write(dst,output)
        with ThreadPoolExecutor(20) as pool:list(pool.map(slot,[(c,n) for c in cases for n in range(len(c['slots']))]))
        print(ds,len(cases),flush=True)
        gen.WORK.pop(ds,None)
if __name__=='__main__':main()
