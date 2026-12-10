"""Native official P7 histories, with routing restricted to deployed donor slots."""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e520_fixed_receiver"))
import generate520 as gen


from roster import select_slots


def official(ds):
    sources = gen.read(HERE.parent / "e394_budget_audit/audit_report.json")["datasets"][ds]["runs"][:7]
    traces = []
    for item in sources:
        path = gen.ROOT / "src/runs" / item["run"] / "traces.jsonl"
        with path.open() as f:
            traces.append({(str(t["dialog_id"]), t["turn_id"]): t for t in map(json.loads, f)})
    dialogs = defaultdict(list)
    rows = gen.read(HERE.parent / "e273_select_train" / f"cache_dev_e335ng_{ds[0]}.json")
    for r in rows:
        did, tid = r["did"], r["tid"]
        states = [table[did,tid] for table in traces]
        assert all(t["question"]==r["q"] and t["db_id"]==r["db"] for t in states)
        assert [t["pred_sql"] or "" for t in states] == [c["raw"] or "" for c in r["cands"][:7]]
        assert tid == len(dialogs[did])
        dialogs[did].append(dict(tid=tid, arms={"independent":{"chains":states}}))
    return [dict(did=did, db=turns[0]["arms"]["independent"]["chains"][0]["db_id"], turns=turns)
            for did,turns in dialogs.items()]


if __name__ == "__main__":
    ds = sys.argv[1]
    data = official(ds)
    for k in (7,6,5):
        slots = select_slots(k)
        output = HERE / f"k{k}"
        output.mkdir(exist_ok=True)
        print(ds,k,slots,flush=True)
        gen.generate(ds,"dev",data=data,core=slots[:-1],arms=("control","pulse"),output=output,
                     request_root=HERE / "generation")
