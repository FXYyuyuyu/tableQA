"""Run the registered e392 trajectory generator with the two dev arms."""
import hashlib
import json
import os
import sys
import sqlite3
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(OUT.parent / "e394_budget_audit"))
from measure import make_prompters
import generate_full as gen
import stream_transport

ARMS = ["independent", "shared_all"]


import copy
from concurrent.futures import ThreadPoolExecutor
G, M, R = gen.G, gen.M, ROOT
signature, Client = gen.signature, gen.Client
ROSTER = json.loads((OUT / "protocol.json").read_text())["slots"]
def run_one(job):
 ds,i=job;print("START",ds,i,os.getpid(),flush=True);tok,cfgs,prompts,dialogs=gen.WORK[ds];d=dialogs[i];db=d['database_id']
 clients=[]
 for k,cfg in enumerate(cfgs):
  llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+(i+k)%2}/v1','EMPTY',retries=1,backoff=0,think=cfg.think)
  llm._client=llm._client.with_options(max_retries=0,timeout=300)
  client=Client(llm,tok,str(i),{},{});client.valid_seed={};clients.append(client)
 drops={c.demo_drop for c in cfgs};assert len(drops)==1
 drop=drops.pop();G.TR._DROP=set(json.loads((R/drop).read_text())) if drop else set()
 states={m:[G.DialogueState(dialog_id=str(i),db_id=db) for _ in range(len(cfgs))] for m in M.MODES};winners={m:[] for m in M.MODES};last={m:(None,0,[None]*len(cfgs)) for m in M.MODES};turns=[]
 with ThreadPoolExecutor(len(cfgs)) as executor:
  for j in range(len(d['interaction'])):
   arms={}
   for m in M.MODES:
    ws,votes,sigs=last[m];traces=[]
    def generate_slot(k):
     cfg,p,c=cfgs[k],prompts[k],clients[k]
     G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None;part=cfg.retrieval_partition;G.TR._TLS.partition=tuple(map(int,part.split('/'))) if part else None;G.TR._TLS.excl=None
     c.cfg_think=cfg.think;c.identity=f'{ds}:{i}:{j}:{m}:{k}';c.last=[]
     state=states[m][k];old,changed=M.intervene(state,m,winners[m],ws,k,votes,ws is not None and sigs[k]==sigs[ws]);history=[dict(sql=t.pred_sql,text=t.carried_text) for t in state.commits]
     tr=G._run_turn(cfg,c,p,state,i,d,j);tr.pop('gold',None);new=state.commits[-1];state.commits=old+[new]
     assert tr['response'].strip() and len(state.commits)==j+1
     tr.update(requests=copy.deepcopy(c.last),history_intervened=changed,original_slot=ROSTER[k],source_slot=k,effective_cfg_think=cfg.think,history_input_sha256=hashlib.sha256(json.dumps(history,ensure_ascii=False,sort_keys=True).encode()).hexdigest())
     return tr
    traces=list(executor.map(generate_slot,range(len(cfgs))))
    ss=[]
    for k,state in enumerate(states[m]):
     try:
      result=signature(state.commits[-1].pred_sql,R/f'data/{ds}/database/{db}/{db}.sqlite')
     except (RuntimeError,sqlite3.OperationalError) as exc:
      if str(exc) not in ('interrupted','expanded signature budget; unknown','expanded signature unique row budget; unknown','signature timeout'):
       raise
      result=None
      traces[k]['signature_unknown']=str(exc)
      print("SIGNATURE_UNKNOWN",ds,i,j,m,k,str(exc),flush=True)
     ss.append(result)
    groups={}
    for k,s in enumerate(ss):
     if s is not None:groups.setdefault(s,[]).append(k)
    if groups:
     win=max(groups.values(),key=lambda v:(len(v),-min(v)));ws=min(win);v=len(win);winners[m].append(copy.deepcopy(states[m][ws].commits[-1]))
    else:ws=None;v=0;winners[m].append(copy.deepcopy(states[m][0].commits[-1]))
    last[m]=(ws,v,ss);arms[m]=dict(chains=traces,winner=ws,votes=v)
   if j==0:
    for k in range(len(cfgs)):assert len({arms[m]['chains'][k]['response'] for m in M.MODES})==1
   turns.append(dict(tid=j,arms=arms))
 from collections import Counter
 counts=Counter()
 for client in clients:counts.update(client.counts)
 return dict(dataset=ds,did=str(i),db=db,turns=turns,counts=dict(counts))

def main(ds):
    stream_transport.H = OUT
    gen.M.MODES = ARMS
    audit = json.loads((OUT.parent / "e394_budget_audit/audit_report.json").read_text())
    configs = [ROOT / "src/runs" / r["run"] / "config.yaml" for r in [audit["datasets"][ds]["runs"][k-1] for k in ROSTER]]
    cfgs = [gen.G.RunConfig.from_yaml(str(p)) for p in configs]
    assert len(cfgs) == 4 and all(c.dataset == ds and not c.dialog_ids for c in cfgs)
    drops = {c.demo_drop for c in cfgs}
    assert len(drops) == 1
    raw = gen.G.load_dialogues(ds, "dev")
    dialogs = [dict(database_id=d["database_id"], interaction=[
        dict(utterance=t["utterance"], query="") for t in d["interaction"]]) for d in raw]
    expected = (422, 1203) if ds == "sparc" else (293, 1007)
    assert (len(dialogs),sum(len(d["interaction"]) for d in dialogs)) == expected
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in configs + [Path(gen.__file__), Path(gen.M.__file__), OUT/"generate.py"]}
    manifest["dialogs"] = hashlib.sha256(json.dumps(dialogs, sort_keys=True).encode()).hexdigest()
    old = json.loads((OUT / f"manifest_{ds}.json").read_text())
    script_key = str((OUT/"generate.py").relative_to(ROOT))
    assert old[script_key] == "aa98e77daad99dd7ab7eebce64a0a765d83ab8f26ce2d9b2d5ca65d5aa2c5a9c"
    assert old == dict(manifest, **{script_key:old[script_key]})
    manifest_path = OUT / f"manifest_resumed_{ds}.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    tok = gen.G.AutoTokenizer.from_pretrained("/data/fxy/models/qwen3-8b", local_files_only=True)
    gen.WORK[ds] = tok, cfgs, make_prompters(cfgs), dialogs
    dest = OUT / ds
    dest.mkdir(exist_ok=True)
    def validate(i, row):
        d = dialogs[i]
        assert row["did"] == str(i) and row["db"] == d["database_id"] and row["dataset"] == ds
        assert len(row["turns"]) == len(d["interaction"])
        for j,t in enumerate(row["turns"]):
            assert t["tid"] == j and set(t["arms"]) == set(ARMS)
            for m in ARMS:
                chains = t["arms"][m]["chains"]
                assert len(chains) == 4 and all(c["question"] == d["interaction"][j]["utterance"]
                        and "gold" not in c and c["source_slot"] == k for k,c in enumerate(chains))
            if j == 0:
                for x,y in zip(*(t["arms"][m]["chains"] for m in ARMS)):
                    assert x["response"] == y["response"] and x["pred_sql"] == y["pred_sql"]
    done = set()
    for path in dest.glob("*.json"):
        i = int(path.stem)
        validate(i, json.loads(path.read_text()))
        done.add(i)
    def generate_and_save(i):
        row = run_one((ds,i))
        validate(i,row)
        path = dest / f"{i}.tmp"
        path.write_text(json.dumps(row,ensure_ascii=False))
        path.replace(path.with_suffix(".json"))

    with ThreadPoolExecutor(int(os.environ.get("DIALOG_WORKERS", "5"))) as pool:
        jobs = {pool.submit(generate_and_save,i): i for i in range(len(dialogs)) if i not in done}
        for future in as_completed(jobs):
            i = jobs[future]
            try:
                future.result()
            except Exception:
                print("DIALOG_FAILED",ds,i,traceback.format_exc(),flush=True)
                continue
            done.add(i)
            print("SAVED", ds, len(done), "/", len(dialogs), flush=True)
    assert len(done) == len(dialogs)


if __name__ == "__main__":
    main(sys.argv[1])
