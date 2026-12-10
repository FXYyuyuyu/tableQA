"""Attribute compact-pool losses using the frozen train selector and archived labels."""
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import pickle
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
DS = "cosql"
TRIO = (0, 5, 6)
OMITTED = (1, 2, 3, 4)


def read(path):
    return json.loads(path.read_text())


def dump(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2))


def main():
    sys.path.insert(0, str(EXPS / "e487_causal_pruning"))
    from score487 import ARCHIVE, frozen_system, select_rows
    sys.path.insert(0, str(EXPS / "e448_cluster_scores"))
    from suite_labels import score_job
    rows = read(EXPS / "e523_compact_roster/rows_full_cosql.json")
    refs = read(EXPS / "e422_observed_exclusion/paired_train_cosql.json")
    meta = read(EXPS / "e383_baseline_interface/pool_cosql_scoped_values.json")
    labels = read(EXPS / "e448_cluster_scores/calibration_cosql.json")
    dialogs = defaultdict(list)
    for row in rows:
        dialogs[row["did"]].append(row)
    lost = {d for d, turns in dialogs.items()
            if all(t["arms"]["seven"]["label"]["ts"] for t in turns)
            and not all(t["arms"]["P167"]["label"]["ts"] for t in turns)}
    won = {d for d, turns in dialogs.items()
           if all(t["arms"]["P167"]["label"]["ts"] for t in turns)
           and not all(t["arms"]["seven"]["label"]["ts"] for t in turns)}
    assert (len(dialogs), len(lost), len(won)) == (600, 18, 11)
    raw = {}
    with (ARCHIVE / "dialogs_cosql.jsonl").open() as stream:
        for d in map(json.loads, stream):
            for t in d["turns"]:
                raw[d["did"], t["tid"]] = [x["pred_sql"] or "" for x in t["arms"]["independent"]["chains"]]
    rosters = {"three": TRIO, "archive": tuple(range(7))}
    rosters.update({f"add_P{k+1}": tuple(sorted(TRIO + (k,))) for k in OMITTED})
    inputs, jobs = [], set()
    for i, (row, ref, m, lab) in enumerate(zip(rows, refs, meta, labels)):
        identity = row["did"], row["tid"]
        assert all((r["did"], r["tid"]) == identity for r in (ref, m, lab))
        if row["did"] not in lost:
            continue
        seq = {a: [raw[identity][k] for k in ks] for a, ks in rosters.items()}
        inputs.append((i, m, seq))
        jobs.update((DS, s, m["gold"], m["db"]) for pool in seq.values() for s in pool)
    cache = pickle.loads((ARCHIVE / "candidate_cache.pkl").read_bytes())
    system = frozen_system()
    replay = select_rows(DS, inputs, jobs, tuple(rosters), cache, {DS: {"S": system}}, refs)
    grades = {}
    pending = set()
    for (i, row, _), result in zip(inputs, replay):
        p = rows[i]["arms"]["P167"]
        assert p["chosen"] == result["arms"]["three"]["chosen"]
        assert p["slots"] == [labels[i]["sqls"][k] for k in TRIO]
        assert p["ok"] == [labels[i]["flags"][k] for k in TRIO]
        for sql, ts in zip(labels[i]["sqls"], labels[i]["flags"]):
            grades["train", DS, row["db"], sql, row["gold"]] = ts
        for a in result["arms"].values():
            s = a["chosen"]
            if s:
                pending.add(("train", DS, row["db"], s, row["gold"]))
    with ProcessPoolExecutor(4) as pool:
        grades.update((k, v["ts"]) for k, v in pool.map(score_job, sorted(pending-grades.keys()), chunksize=2))
    output = defaultdict(list)
    for (i, row, seq), result in zip(inputs, replay):
        lab = labels[i]
        def execution_groups(indices):
            grouped = defaultdict(list)
            for k in indices:
                ex = cache[DS, raw[row["did"], row["tid"]][k], row["gold"], row["db"]]["value"]["executions"][lab["sqls"][k]]
                if ex is not None:
                    grouped[ex["sig"]].append(k+1)
            return sorted(grouped.values(), key=lambda g: (-len(g), g[0]))
        def graded(s):
            return bool(s) and grades["train", DS, row["db"], s, row["gold"]]
        output[row["did"]].append(dict(
            tid=row["tid"], db=row["db"], q=row["q"], gold=row["gold"],
            three=rows[i]["arms"]["P167"]["chosen"], seven=refs[i]["sql"],
            three_ok=rows[i]["arms"]["P167"]["label"]["ts"],
            correct_slots=[k+1 for k, flag in enumerate(lab["flags"]) if flag],
            sqls=lab["sqls"], clusters3=execution_groups(TRIO), clusters7=execution_groups(range(7)),
            add={a: dict(sql=v["chosen"], ts=graded(v["chosen"])) for a,v in result["arms"].items() if a.startswith("add_")},
        ))
    dump("lost_dialogues.json", output)
    dump("summary.json", dict(seven_only=sorted(lost,key=int), three_only=sorted(won,key=int),
        addback_whole={f"P{k+1}":[d for d, turns in output.items() if all(t["add"][f"add_P{k+1}"]["ts"] for t in turns)]
                       for k in OMITTED}))
    audit_sharing()


def audit_sharing():
    sys.path.insert(0, str(EXPS / "e497_selector_history"))
    spec = importlib.util.spec_from_file_location("e497_carry", EXPS / "e497_selector_history/replay.py")
    rule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rule)
    choose = rule.choose
    out = {}
    for ds in ("sparc", "cosql"):
        rows = read(EXPS/f"e523_compact_roster/rows_full_{ds}.json")
        prior = {}; histories = []
        votes = defaultdict(list); by_dialogue = defaultdict(lambda: defaultdict(list))
        gates = Counter(); flips = []
        for r in rows:
            did, tid, db, q = (r[k] for k in ("did","tid","db","q"))
            if tid==0:
                prior = dict.fromkeys(("broad", "grounded"))
                histories = []
            arm = r["arms"]["P167"]
            incumbent = arm["chosen"]
            flags = {"baseline": arm["label"]["ts"]}
            for name, s in prior.items():
                k = choose(ds, db, q, incumbent, arm["slots"], s, predicates_only=True,
                           past_questions=" ".join(histories) if name=="grounded" else None)
                flags[name] = arm["ok"][k] if k is not None else flags["baseline"]
                prior[name] = arm["slots"][k] if k is not None else incumbent
                if k is not None:
                    gates[name]+=1
                    flips.append([did,tid,name,flags["baseline"],flags[name]])
            for name, flag in flags.items():
                votes[name].append(flag)
                by_dialogue[did][name].append(flag)
            histories.append(q)
        baseline = votes["baseline"]
        diff = lambda a,b: [sum(x and not y for x,y in zip(a,b)),sum(y and not x for x,y in zip(a,b))]
        out[ds] = dict(triggers=dict(gates), flips=flips,
                       qm={a:diff(v,baseline) for a,v in votes.items() if a!="baseline"},
                       im={a:diff([all(v[a]) for v in by_dialogue.values()],[all(v["baseline"]) for v in by_dialogue.values()]) for a in prior})
    dump("selector_transfer.json", out)


if __name__ == "__main__":
    if "sharing" in sys.argv:
        audit_sharing()
    else:
        main()
