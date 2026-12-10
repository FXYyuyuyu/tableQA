"""Run the registered e392 trajectory generator with the two dev arms."""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(OUT.parent / "e394_budget_audit"))
from measure import make_prompters
import generate_full as gen
import stream_transport

ARMS = ["independent", "shared_all"]


def main(ds):
    stream_transport.H = OUT
    gen.M.MODES = ARMS
    audit = json.loads((OUT.parent / "e394_budget_audit/audit_report.json").read_text())
    configs = [ROOT / "src/runs" / r["run"] / "config.yaml" for r in audit["datasets"][ds]["runs"][:7]]
    cfgs = [gen.G.RunConfig.from_yaml(str(p)) for p in configs]
    assert len(cfgs) == 7 and all(c.dataset == ds and not c.dialog_ids for c in cfgs)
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
    manifest_path = OUT / f"manifest_{ds}.json"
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
                assert len(chains) == 7 and all(c["question"] == d["interaction"][j]["utterance"]
                        and "gold" not in c and c["source_slot"] == k for k,c in enumerate(chains))
            if j == 0:
                for x,y in zip(*(t["arms"][m]["chains"] for m in ARMS)):
                    assert x["response"] == y["response"] and x["pred_sql"] == y["pred_sql"]
    done = set()
    for path in dest.glob("*.json"):
        i = int(path.stem)
        validate(i, json.loads(path.read_text()))
        done.add(i)
    with ThreadPoolExecutor(int(os.environ.get("DIALOG_WORKERS", "5"))) as pool:
        jobs = {pool.submit(gen.run_one, (ds,i)): i for i in range(len(dialogs)) if i not in done}
        for future in as_completed(jobs):
            i = jobs[future]
            row = future.result()
            validate(i,row)
            path = dest / f"{i}.tmp"
            path.write_text(json.dumps(row,ensure_ascii=False))
            path.replace(path.with_suffix(".json"))
            done.add(i)
            print("SAVED", ds, len(done), "/", len(dialogs), flush=True)
    assert len(done) == len(dialogs)


if __name__ == "__main__":
    main(sys.argv[1])
