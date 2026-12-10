import sys
import pickle
import json
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import sqlparse
from run523 import H,panel,base
ds,mode=sys.argv[1:3]
output=H/"p6" if "p6" in sys.argv[3:] else H
sys.path.insert(0,str(H.parent/"e487_causal_pruning"))
from score487 import ARCHIVE,frozen_system,score_job,select_rows
from score487 import E

ROSTERS={"P157":(0,4,6),"P237":(1,2,6),"P732":(6,2,1),"P167":(0,5,6),"P567":(4,5,6),"P1567":(0,4,5,6)}

def summary(rows):
    metrics={}
    for a in rows[0]["arms"]:
        g=defaultdict(list)
        for r in rows:g[r["did"]].append(r["arms"][a])
        m={}
        for metric in ("em","ex","ts"):
            m["qm_"+metric]=sum(r["arms"][a]["label"][metric] for r in rows)
            m["im_"+metric]=sum(all(x["label"][metric] for x in d) for d in g.values())
        m["covered"]=sum(any(r["arms"][a]["ok"]) for r in rows)
        m["wrong_pairs"]=sum(r["arms"][a]["wrong_pairs"] for r in rows)
        metrics[a]=m
    return metrics


def main():
    rows=base.read(H.parent/"e383_baseline_interface"/f"pool_{ds}_scoped_values.json")
    refs=base.read(H.parent/"e422_observed_exclusion"/f"paired_train_{ds}.json")
    ids={d for d,_ in panel(ds)}
    triggers=Counter()
    arms=tuple(ROSTERS) if mode in ("archive","full") else ("own","strict","targeted")
    if mode=="full":
        ids={r["did"] for r in rows}
        arms=("P157","P732","P167")
    archived={}
    if mode in ("archive","full"):
        with (ARCHIVE/f"dialogs_{ds}.jsonl").open() as stream:
            for item in map(json.loads,stream):
                if item["did"] in ids:
                    for t in item["turns"]:
                        archived[item["did"],t["tid"]]=[x["pred_sql"] or "" for x in t["arms"]["independent"]["chains"]]
        arms=(*arms,"archive")
    verified=base.read(H.parent/"e448_cluster_scores"/f"calibration_{ds}.json")
    inputs=[];jobs=set()
    for i,r in enumerate(rows):
        if r["did"] not in ids:continue
        if mode in ("archive","full"):
            raw=archived[r["did"],r["tid"]]
            seq={a:[raw[k] for k in ks] for a,ks in ROSTERS.items() if a in arms}
            seq["archive"]=raw
        else:
            t=base.read(output/ds/(r["did"]+".json"))[r["tid"]]
            seq={a:[x["sql"] if len(sqlparse.split(x["sql"]))==1 else "" for x in t[a]] for a in arms}
            for a in arms:
                triggers[a]+=int(any(x["borrowed"] for x in t[a]))
        inputs.append((i,r,seq))
        jobs.update((ds,s,r["gold"],r["db"]) for pool in seq.values() for s in pool)
    cache=pickle.loads((ARCHIVE/"candidate_cache.pkl").read_bytes())
    system=frozen_system()
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v["error"])
    for job in jobs:
        if not job[1]:cache[job]=empty
    result=select_rows(ds,inputs,jobs,arms,cache,{ds:{"S":system}},refs)
    todo={("train",ds,r["db"],a["chosen"],r["gold"]) for r in result for a in r["arms"].values() if a["chosen"]}
    for (i,row,seq),r in zip(inputs,result):
        todo.add(("train",ds,r["db"],refs[i]["sql"],r["gold"]))
        if mode=="online":
            todo.update(("train",ds,r["db"],s,r["gold"]) for v in r["arms"].values() for s in v["slots"] if s)
    grades={}
    for i,row,_ in inputs:
        grades["train",ds,row["db"],refs[i]["sql"],row["gold"]]=verified[i]["base"]
    previous=output/f"rows_{mode}_{ds}.json"
    if previous.is_file():
        for r in base.read(previous):
            for name,v in r["arms"].items():
                if name!="seven" and v["chosen"]:
                    grades.setdefault(("train",ds,r["db"],v["chosen"],r["gold"]),v["label"])
    with ProcessPoolExecutor(4) as pool:
        grades.update(pool.map(score_job,sorted(todo-grades.keys()),chunksize=2))
    for (i,row,seq),r in zip(inputs,result):
        for a,vals in r["arms"].items():
            vals["label"]=grades["train",ds,r["db"],vals["chosen"],r["gold"]] if vals["chosen"] else dict.fromkeys(("em","ex","ts"),False)
            packets=[cache[ds,s,r["gold"],r["db"]]["value"] for s in seq[a]]
            ok=vals["ok"]=[bool(s) and p["labels"][s]["normal"]["ts"] for s,p in zip(vals["slots"],packets)]
            if mode=="online":
                ok=vals["ok"]=[bool(s) and grades["train",ds,r["db"],s,r["gold"]]["ts"] for s in vals["slots"]]
            else:
                ks=ROSTERS.get(a,tuple(range(7)))
                assert vals["slots"]==[verified[i]["sqls"][k] for k in ks]
                ok=vals["ok"]=[verified[i]["flags"][k] for k in ks]
            ex=[system._E.get((r["db"],s)) for s in vals["slots"]]
            vals["wrong_pairs"]=sum(bool(not ok[j] and not ok[k] and ex[j] and ex[k] and ex[j]["sig"]==ex[k]["sig"]) for j,k in combinations(range(len(ok)),2))
        if "archive" in r["arms"]:
            ar=r["arms"].pop("archive")
            assert ar["slots"]==verified[i]["sqls"] and ar["ok"]==verified[i]["flags"] and ar["label"]["ts"]==verified[i]["base"]["ts"]
        assert refs[i]["did"]==r["did"] and refs[i]["tid"]==r["tid"]
        r["arms"]["seven"]=dict(label=grades["train",ds,r["db"],refs[i]["sql"],r["gold"]],ok=verified[i]["flags"],wrong_pairs=0)
    m=summary(result)
    m["seven"].pop("wrong_pairs")
    report=dict(metrics=m,trigger_turns=triggers,turns=len(result),dialogues=len(ids))
    base.write(output/f"rows_{mode}_{ds}.json",result)
    base.write(output/f"{mode}_{ds}.json",report)
    print(report,flush=True)

if __name__=="__main__":main()
