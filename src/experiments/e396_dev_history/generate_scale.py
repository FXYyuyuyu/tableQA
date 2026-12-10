"""Same seven dev chains with independent histories on Qwen3-4B or Qwen3-14B."""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen

from generate import gen, make_prompters, stream_transport, ROOT, OUT


def main(size,ds):
    assert size in ("4","14") and ds in ("sparc","cosql")
    model = f"Qwen3-{size}B"
    directory = OUT/f"q{size}b"
    dest = directory/ds
    dest.mkdir(parents=True,exist_ok=True)
    stream_transport.H = directory
    gen.M.MODES = ["independent"]
    ports = [8017,8018] if size=="4" else [8017]
    for port in ports:
        with urlopen(f"http://127.0.0.1:{port}/v1/models",timeout=10) as r:
            assert [m["id"] for m in json.load(r)["data"]] == [model]
    original_client = gen.G.StreamingClient
    def client(_,url,*args,**kwargs):
        return original_client(model,url if size=="4" else url.replace(":8018/",":8017/"),*args,**kwargs)
    gen.G.StreamingClient = client
    audit = json.loads((OUT.parent/"e394_budget_audit/audit_report.json").read_text())
    files = [ROOT/"src/runs"/r["run"]/"config.yaml" for r in audit["datasets"][ds]["runs"][:7]]
    cfgs = [gen.G.RunConfig.from_yaml(str(p)) for p in files]
    for cfg in cfgs:
        assert cfg.model=="Qwen3-8B" and cfg.dataset==ds and not cfg.dialog_ids
        cfg.model=model
    raw = gen.G.load_dialogues(ds,"dev")
    dialogs = [dict(database_id=d["database_id"],interaction=[dict(utterance=t["utterance"],query="") for t in d["interaction"]]) for d in raw]
    assert (len(dialogs),sum(len(d["interaction"]) for d in dialogs)) == ((422,1203) if ds=="sparc" else (293,1007))
    model_path=Path(f"/data/fxy/models/qwen3-{size}b")
    tok = gen.G.AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
    gen.WORK[ds] = tok,cfgs,make_prompters(cfgs),dialogs
    manifest = dict(model=model,ports=ports,split="dev",arms=gen.M.MODES,files={
        str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*files,Path(gen.__file__),Path(gen.M.__file__),Path(__file__),model_path/"config.json",model_path/"tokenizer_config.json"]})
    manifest_file=directory/f"manifest_{ds}.json"
    if manifest_file.exists():assert manifest==json.loads(manifest_file.read_text())
    else:manifest_file.write_text(json.dumps(manifest,indent=2))
    def check(i,row):
        d=dialogs[i]
        assert row["did"]==str(i) and row["db"]==d["database_id"] and len(row["turns"])==len(d["interaction"])
        for j,t in enumerate(row["turns"]):
            assert t["tid"]==j and set(t["arms"])=={"independent"}
            chains=t["arms"]["independent"]["chains"]
            assert len(chains)==7 and all(tr["source_slot"]==k and tr["question"]==d["interaction"][j]["utterance"] and "gold" not in tr for k,tr in enumerate(chains))
    done=set()
    for p in dest.glob("*.json"):
        i=int(p.stem)
        check(i,json.loads(p.read_text()))
        done.add(i)
    with ThreadPoolExecutor(int(os.environ.get("DIALOG_WORKERS","4"))) as pool:
        jobs={pool.submit(gen.run_one,(ds,i)):i for i in range(len(dialogs)) if i not in done}
        for f in as_completed(jobs):
            i=jobs[f];row=f.result();check(i,row)
            p=dest/f"{i}.tmp";p.write_text(json.dumps(row,ensure_ascii=False));p.replace(p.with_suffix(".json"))
            done.add(i)
            print("SAVED",model,ds,len(done),"/",len(dialogs),flush=True)
    assert len(done)==len(dialogs)


if __name__=="__main__":
    main(*sys.argv[1:])
