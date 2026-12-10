"""Apply the unchanged repair, selection and evaluation stack to the new recipient."""
import argparse
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

# Capture arguments before the legacy evaluator imports alter sys.argv.
cli = tuple(sys.argv[1:])

from generate520 import ARMS, EXPS, HERE, RECEIVER, chains, dialogues, read, sqls, write
from common479 import mirror
from metrics520 import summarize
sys.path.insert(0, str(EXPS / "e487_causal_pruning"))
from score487 import ARCHIVE, frozen_system, score_job, select_rows


def score(ds):
    plan = read(HERE / f"plan_train_{ds}.json")
    events = {}
    for did,item in plan.items():
        trace = read(HERE / "train" / ds / f"{did}.json")
        assert trace["db"] == item["db"] and trace["did"] == did
        assert [t["tid"] for t in trace["turns"]] == list(range(item["first"],item["turns"]))
        events.update({(did,t["tid"]):t for t in trace["turns"]})
    native = {d["did"]:d for d in dialogues(ds,"train") if d["did"] in plan}
    table = list(mirror(ds))
    meta = read(EXPS / "e383_baseline_interface" / f"pool_{ds}_scoped_values.json")
    canon = read(EXPS / "e422_observed_exclusion" / f"paired_train_{ds}.json")
    cache = pickle.loads((ARCHIVE / "candidate_cache.pkl").read_bytes())
    empty = next(v for (_,s,_,_),v in cache.items() if s=="" and not v["error"])
    armnames = ("archive",*ARMS)
    inputs, jobs = [],set()
    for i,(r,ref) in enumerate(zip(meta,table)):
        did,tid,db = r["did"],r["tid"],r["db"]
        assert (did,tid,db)==(ref["did"],ref["tid"],ref["db"])
        if did not in native:
            continue
        raw=sqls(chains(native[did]["turns"][tid]))
        seq = dict.fromkeys(armnames,raw)
        if (did,tid) in events:
            for a in ARMS:
                seq[a] = events[did,tid]["arms"][a]["sqls"]
                assert seq[a][:RECEIVER] == raw[:RECEIVER]
        jobs.update((ds,s,r["gold"],db) for pool in seq.values() for s in pool)
        inputs.append((i,r,seq))
    for key in jobs-cache.keys():
        if not key[1]:
            cache[key]=empty
    print(ds,"new candidates",len(jobs-cache.keys()),flush=True)
    scored=select_rows(ds,inputs,jobs,armnames,cache,{ds:{"S":frozen_system()}},canon)
    known, pending = {},set()
    by_i={i:r for (i,_,_),r in zip(inputs,scored)}
    for i,r in by_i.items():
        ref=table[i]
        assert r["arms"]["archive"]==dict(chosen=ref["selected"],slots=ref["sqls"])
        key=lambda sql: ("train",ds,r["db"],sql,r["gold"])
        known[key(ref["selected"])]=ref["labels"]
        for a in r["arms"].values():
            pending.add(key(a["chosen"]))
            pending.update(key(s) for j,s in enumerate(a["slots"]) if s and s!=ref["sqls"][j])
    with ProcessPoolExecutor(6) as pool:
        known.update(pool.map(score_job,sorted(pending-known.keys()),chunksize=2))
    rows=[]
    for i,ref in enumerate(table):
        r=by_i.get(i)
        if r is None:
            r={k:ref[k] for k in ("did","tid","db")}
            r["labels"]=dict.fromkeys(armnames,ref["labels"])
            r["coverage"]=dict.fromkeys(armnames,ref["correct"])
        else:
            key=lambda sql: ("train",ds,r["db"],sql,r["gold"])
            r["labels"]={a:known[key(v["chosen"])] for a,v in r["arms"].items()}
            r["coverage"]={a:[ref["correct"][j] if s==ref["sqls"][j] else bool(s) and known[key(s)]["ts"]
                              for j,s in enumerate(v["slots"])] for a,v in r["arms"].items()}
        rows.append(r)
    result=summarize(rows,plan,events)
    write(HERE / f"paired_train_{ds}.json",rows)
    write(HERE / f"report_train_{ds}.json",result)
    print(ds,result["effects"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("sparc", "cosql"))
    score(parser.parse_args(cli).dataset)
