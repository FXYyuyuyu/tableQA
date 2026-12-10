"""Score the native compact rollouts against a same-batch no-message control."""
import json
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
DS = "cosql"
SLOTS = (0,5,6)
ARMS = ("archive3","control","pulse")
sys.path.insert(0, str(EXPS / "e487_causal_pruning"))
from score487 import ARCHIVE, frozen_system, select_rows
sys.path.insert(0, str(EXPS / "e448_cluster_scores"))
from suite_labels import score_job


def read(path):
    return json.loads(path.read_text())


def main(ds=DS, folder=HERE):
    plan = read(folder/"transfer_plan.json")["selected"]
    outputs = {did:read(folder/"generation"/f"{did}.json") for did in plan}
    raw = {}
    with (ARCHIVE/f"dialogs_{ds}.jsonl").open() as stream:
        for d in map(json.loads,stream):
            if d["did"] in outputs:
                raw[d["did"]] = [[t["arms"]["independent"]["chains"][k]["pred_sql"] or "" for k in SLOTS] for t in d["turns"]]
    for did, turns in outputs.items():
        assert [t["tid"] for t in turns]==list(range(plan[did]["first"],len(raw[did])))
    rows = read(EXPS/f"e383_baseline_interface/pool_{ds}_scoped_values.json")
    ref = read(EXPS/f"e523_compact_roster/rows_full_{ds}.json")
    inputs = []; jobs = set()
    for i,r in enumerate(rows):
        did,tid = r["did"],r["tid"]
        if did not in outputs: continue
        archived = raw[did][tid]
        first = plan[did]["first"]
        seq = dict.fromkeys(ARMS,archived)
        if tid>=first:
            t = outputs[did][tid-first]
            for a in ARMS[1:]:seq[a] = archived[:2]+[t[a]["sql"]]
        inputs.append((i,r,seq))
        jobs.update((ds,s,r["gold"],r["db"]) for pool in seq.values() for s in pool)
    cache = pickle.loads((ARCHIVE/"candidate_cache.pkl").read_bytes())
    empty = next(v for (_,s,_,_),v in cache.items() if not s and not v["error"])
    for job in jobs:
        if not job[1]:cache[job] = empty
    result = select_rows(ds,inputs,jobs,ARMS,cache,{ds:{"S":frozen_system()}})
    grades = {}; pending = set()
    for (i,row,_),r in zip(inputs,result):
        original = ref[i]["arms"]["P167"]
        assert original["chosen"]==r["arms"]["archive3"]["chosen"] and original["slots"]==r["arms"]["archive3"]["slots"]
        def key(sql):return ("train",ds,r["db"],sql,r["gold"])
        grades[key(original["chosen"])] = original["label"]["ts"]
        grades.update({key(s):f for s,f in zip(original["slots"],original["ok"]) if s})
        pending.update(key(s) for a in r["arms"].values() for s in [*a["slots"],a["chosen"]] if s)
    with ProcessPoolExecutor(4) as pool:
        grades.update((k,v["ts"]) for k,v in pool.map(score_job,sorted(pending-grades.keys()),chunksize=2))
    counts = defaultdict(Counter); grouped = defaultdict(list); flips = []
    for r in result:
        did,tid = r["did"],r["tid"]
        label = lambda s: bool(s) and grades["train",ds,r["db"],s,r["gold"]]
        panel = plan[did]["panel"]; first = plan[did]["first"]
        for a in r["arms"].values():
            a["ts"] = label(a["chosen"]);a["ok"] = [label(s) for s in a["slots"]]
        grouped[did].append(r)
        c = counts[panel];c["turns"] += 1
        for a in ARMS:
            c["qm_"+a] += r["arms"][a]["ts"]
        for metric in ("ts","coverage"):
            v = [r["arms"][a]["ts"] if metric=="ts" else any(r["arms"][a]["ok"]) for a in ARMS[1:]]
            if v[0]!=v[1]:
                c[f"{metric}_{'win' if v[1] else 'loss'}"] += 1
        if tid>=first:
            generated = outputs[did][tid-first]
            c["generated_turns_per_arm"] += 1
            c["receiver_sql_changed"] += generated["control"]["sql"]!=generated["pulse"]["sql"]
            if tid==first:
                assert generated["control"]["request"]!=generated["pulse"]["request"]
                c["receiver_sql_changed_on_message"] += generated["control"]["sql"]!=generated["pulse"]["sql"]
            a,b=(r["arms"][a] for a in ARMS[1:])
            if a["ts"]!=b["ts"]:
                flips.append(dict(did=did,tid=tid,first=tid==first,win=b["ts"],panel=panel,q=r["q"],
                                  control=a["chosen"],pulse=b["chosen"]))
    for did,g in grouped.items():
        c = counts[plan[did]["panel"]];c["dialogues"] += 1
        ims = {a:all(t["arms"][a]["ts"] for t in g) for a in ARMS}
        for a,v in ims.items():c["im_"+a] += v
        if ims["pulse"]!=ims["control"]:c[f"im_{'win' if ims['pulse'] else 'loss'}"]+=1
    unique_requests = {row[a]["request"] for turns in outputs.values() for row in turns for a in ARMS[1:]}
    assert all((folder/"generation/requests"/ds/f"{key}.json").exists() for key in unique_requests)
    report = {"panels":counts,"unique_model_requests":len(unique_requests),"flips":flips}
    for fname,data in (("transfer_scores.json",report),("transfer_rows.json",result)):
        (folder/fname).write_text(json.dumps(data,indent=2,ensure_ascii=False))
    print(report,flush=True)

if __name__=="__main__":
    main()
