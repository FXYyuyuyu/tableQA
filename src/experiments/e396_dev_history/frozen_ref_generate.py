import json
import hashlib
import sys
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from generate import gen, make_prompters, stream_transport, ROOT, OUT
from mtsql.state.dialogue import TurnCommit
from mtsql.state.sql_state import extract

G = gen.G
DEST = OUT / "frozen_ref"
def read(p): return json.loads(p.read_text())
def failed(c): return not c["pred_sql"] or c["exec"]["status"] != "ok"

def run(ds):
    files = [ROOT/"src/runs"/r["run"]/"config.yaml" for r in read(OUT.parent/"e394_budget_audit/audit_report.json")["datasets"][ds]["runs"][:7]]
    from mtsql.pipeline import runner
    import os
    sys.path.insert(0,str(OUT.parent/"e363_parser_integrity"))
    import legacy_parser
    runner.structured_postprocess=legacy_parser.structured_postprocess
    os.environ["MTSQL_VALUE_SNAP_POLICY"]="legacy"
    archives=[]
    for f in files:
        with (f.parent/"traces.jsonl").open() as fp:
            archives.append({(str(r["dialog_id"]),r["turn_id"]):r for r in map(json.loads,fp)})
    cfgs = [G.RunConfig.from_yaml(str(p)) for p in files]
    assert all(c.history_mode=="response" and c.history_source=="predicted" for c in cfgs)
    tok=G.AutoTokenizer.from_pretrained("/data/fxy/models/qwen3-8b",local_files_only=True)
    prompts=make_prompters(cfgs)
    stream_transport.H=DEST
    drops={c.demo_drop for c in cfgs}
    assert len(drops)==1
    drop=drops.pop()
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    dest=DEST/ds
    dest.mkdir(exist_ok=True)
    def one(path):
        out=dest/path.name
        if out.exists(): return
        d=read(path); db=d["db"]; did=d["did"]; i=int(did)
        states=[G.DialogueState(did,db) for _ in cfgs]
        dialog=dict(database_id=db,interaction=[dict(utterance=t["arms"]["independent"]["chains"][0]["question"],query="") for t in d["turns"]])
        prev=[]; winner=None; votes=0; record=[]; histories=[[] for _ in cfgs]
        for j,t in enumerate(d["turns"]):
            refs=[a[did,j] for a in archives]; assert all(c["question"]==dialog["interaction"][j]["utterance"] and c["db_id"]==db for c in refs); chains=[]; interventions=[]; generated=[]
            for k,(state,ref,cfg) in enumerate(zip(states,refs,cfgs)):
                old=list(state.commits)
                if votes>=4 and prev[k]["exec"]["status"]=="ok" and prev[k]["exec"]["n_rows"]==0:
                    w=prev[winner]["pred_sql"]; assert w
                    last=old[-1]; txt=last.carried_text
                    matches=list(re.finditer(r'(?im)^\s*SQL\s*:\s*',txt))
                    filled=(txt[:matches[-1].start()] if matches else txt+"\n")+"SQL: "+w
                    state.commits[-1]=replace(last,pred_sql=w,carried_text=filled,sql_state=extract(w).to_dict())
                    interventions.append(k)
                hist=[dict(sql=c.pred_sql,text=c.carried_text) for c in state.commits]
                same=hist==histories[k]
                histories[k].append(dict(sql=ref["pred_sql"],text=ref["response"]))
                if same:
                    c=ref
                    commit=TurnCommit(j,c["question"],c["pred_sql"],c["response"],c["sql_state"])
                else:
                    G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
                    G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split("/"))) if cfg.retrieval_partition else None
                    G.TR._TLS.excl=None
                    llm=G.StreamingClient("Qwen3-8B",f"http://127.0.0.1:{8017+(i+k)%2}/v1","EMPTY",think=cfg.think)
                    client=gen.Client(llm,tok,did,{},{}); client.valid_seed={}; client.cfg_think=cfg.think
                    client.identity=f"{ds}:{i}:{j}:frozen_ref:{k}"; client.last=[]
                    c=G._run_turn(cfg,client,prompts[k],state,i,dialog,j)
                    commit=state.commits[-1]; generated.append(k)
                state.commits=old+[commit]; chains.append(c)
            record.append(dict(sql=[c["pred_sql"] or "" for c in chains],interventions=interventions,generated=generated))
            winner,votes=None,0
            if j+1<len(d["turns"]) and re.search(r"\b(those|these|them|their|of the above)\b",dialog["interaction"][j+1]["utterance"],re.I) and any(c["exec"]["status"]=="ok" and c["exec"]["n_rows"]==0 for c in chains):
                sigs=[gen.signature(c["pred_sql"],ROOT/f"data/{ds}/database/{db}/{db}.sqlite") if c["exec"]["status"]=="ok" and c["exec"]["n_rows"]>0 else None for c in chains]
                freq=Counter(s for s in sigs if s is not None)
                votes=max(freq.values(),default=0)
                winner=next((k for k,s in enumerate(sigs) if s is not None and freq[s]==votes),None)
            prev=chains
        temp=out.with_suffix(".tmp");temp.write_text(json.dumps(dict(did=did,db=db,turns=record)));temp.replace(out)
    with ThreadPoolExecutor(8) as pool:list(pool.map(one,(OUT/ds).glob("*.json")))

if __name__=="__main__":run(sys.argv[1])
