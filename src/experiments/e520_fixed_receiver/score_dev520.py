"""Score the full development folds with the same evaluator used for e517."""
import importlib.util
import json
import os
import pickle
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.argv = [sys.argv[0], "history"]
sys.path.insert(0, str(EXPS / "e396_dev_history"))
import evaluate as dev

from metrics520 import summarize

ARMS = ["archive", "control", "pulse", "shared"]


def read(path):
    return json.loads(path.read_text())


def native_inputs(ds, rows):
    output = {a:[] for a in ARMS}
    plan = read(HERE / f"plan_dev_{ds}.json")
    last_did = None
    for r in rows:
        did,tid = r["did"],r["tid"]
        if last_did != did:
            trace = read(dev.HERE / ds / f"{did}.json")
            last_did = did
            assert trace["db"] == r["db"]
            events = {}
            if did in plan:
                branch = read(HERE / "dev" / ds / f"{did}.json")
                assert branch["db"]==r["db"] and branch["did"]==did
                events = {t["tid"]:t["arms"] for t in branch["turns"]}
                assert sorted(events)==list(range(plan[did]["first"],plan[did]["turns"]))
        chains = trace["turns"][tid]["arms"]["independent"]["chains"]
        assert len(chains) == 7 and all(c["question"] == r["q"] for c in chains)
        original = [c["pred_sql"] or "" for c in chains]
        for a in ARMS:
            pool = [s or "" for s in events[tid][a]["sqls"]] if tid in events and a!="archive" else original
            assert pool[:6] == original[:6]
            output[a].append(pool)
    return output


def score(output=None, *, candidate_views=None, reference="independent", branch_dir=HERE, arms=ARMS,
          evaluator_transform=None):
    output = output if output is not None else HERE / "evaluation"
    output.mkdir(exist_ok=True)
    dev.OUTPUT,dev.ARMS,dev.frozen_inputs = output,arms,native_inputs
    if candidate_views is not None:
        dev.build_tables = candidate_views
    os.environ.update(EXPERIMENT_OUT=str(output),EXPERIMENT_MODES=",".join(["baseline","typed_select",*arms]))
    cache = output/"work_cache.pkl"
    if not cache.exists():
        shutil.copy2(EXPS/"e517_native_four/evaluation/work_cache.pkl",cache)
    # The submission rewrites depend only on SQL, question, and database.
    # Reuse identical work across arms while running the same frozen rules.
    original = (dev.SELECTION / "expanded_evaluator.txt").read_text()
    marker = "from h1_rule import rewrite as h1b"
    assert original.count(marker) == 1
    memoized = original.replace(marker, marker + "\n        h1b=lru_cache(None)(h1b)\n        rw['rewrite']=lru_cache(None)(rw['rewrite'])")
    if evaluator_transform is not None:
        memoized = evaluator_transform(memoized)
    (output / "expanded_evaluator.txt").write_text(memoized)
    dev.SELECTION = output
    # Apply the same official handling of terminal chat markers used by the
    # archived independent dev baseline on both branches.
    dev.run()
    spec = importlib.util.spec_from_file_location("guard_reference520",EXPS/"e429_final_system/replay.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    work = pickle.loads(cache.read_bytes())
    for ds in ("sparc","cosql"):
        records = read(output / f"paired_{ds}.json")
        rows = list(guard.rows("dev",ds))
        assert [(r["did"],r["tid"]) for r in rows] == [(r["did"],r["tid"]) for r in records]
        with_guard = [dict(did=r["did"],tid=r["tid"],db=r["db"],labels={},coverage={},sql={}) for r in rows]
        for a in arms:
            state = None
            predictions = guard.predictions(output/f"pred_{ds}_{a}.sql",rows)
            for r,b,s,dst in zip(rows,records,predictions,with_guard):
                if not r["tid"]:
                    state = None
                new,state,_ = guard.submit(r["q"],s,guard.ROOT/"data"/ds/"database"/r["db"]/(r["db"]+".sqlite"),state)
                info = b["arms"][a]
                label = info["final"]
                if new != s:
                    gold = " ".join(r["gold"].strip("\t ;").split())
                    label = work.get(("label",(ds,new or "SELECT *",gold,r["db"])),{}).get("value")
                    if label is None:
                        label = guard.scoring.label("dev",ds,r["db"],new,r["gold"])
                dst["labels"][a]=label
                dst["coverage"][a]=info["slots"]
                dst["sql"][a]=new
        archive = read(EXPS/"e429_final_system"/f"paired_{ds}.json")
        assert [(r["did"],r["tid"],r["db"]) for r in with_guard] == [(r["did"],r["tid"],r["db"]) for r in archive]
        diagnostic = sum(r["labels"]["archive"]["ts"] != old["arms"][reference]["final"]["ts"]
                         for r,old in zip(with_guard,archive))
        report_dir = HERE
        if reference == "full":
            e422 = read(EXPS/"e422_observed_exclusion"/f"paired_dev_{ds}.json")
            assert [(r["did"],r["tid"],r["db"]) for r in with_guard] == [(r["did"],r["tid"],r["db"]) for r in e422]
            assert all(r["sql"]["archive"] == old["sql"] and r["labels"]["archive"] == old["after"]
                       for r,old in zip(with_guard,e422)), ds
            assert all(r["coverage"]["archive"] == old["arms"]["full"]["slots"]
                       for r,old in zip(with_guard,archive)), ds
            assert diagnostic == 0
            report_dir = output
        plan = read(branch_dir / f"plan_dev_{ds}.json")
        events = {}
        for did in plan:
            record = read(branch_dir / "dev" / ds / f"{did}.json")
            events.update({(did,t["tid"]):t for t in record["turns"]})
        result = summarize(with_guard,plan,events)
        result["archive_reference"]=reference
        result["archive_ts_disagreements"]=diagnostic
        (report_dir / f"paired_dev_{ds}.json").write_text(json.dumps(with_guard,ensure_ascii=False))
        (report_dir / f"report_dev_{ds}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(ds,result["effects"],flush=True)


if __name__=="__main__":
    score()
