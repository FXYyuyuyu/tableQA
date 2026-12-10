import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import pickle
import sqlparse
from native522 import H,read,write,panel

ds=sys.argv[1]
EXPS=H.parent
if "expanded" in sys.argv[2:]:
    from expanded522 import H, panel
elif "native_roles" in sys.argv[2:]:
    from native_roles522 import H, panel
sys.path.insert(0,str(EXPS/"e487_causal_pruning"))
from score487 import ARCHIVE, frozen_system, score_job, select_rows

def compare(a,b):
    assert len(a)==len(b)
    return [sum(x and not y for x,y in zip(a,b)),sum(y and not x for x,y in zip(a,b))]


def grade(ds):
    meta=read(EXPS/"e383_baseline_interface"/f"pool_{ds}_scoped_values.json")
    refs=read(EXPS/"e422_observed_exclusion"/f"paired_train_{ds}.json")
    ids={did for did,_ in panel(ds)}
    traces={d:read(H/ds/f"{d}.json") for d in ids}
    inputs=[];jobs=set();arms=("own","peer")
    for i,r in enumerate(meta):
        if r["did"] in ids:
            event=traces[r["did"]][r["tid"]]
            seq={a:[v["sql"] if len(sqlparse.split(v["sql"]))==1 else "" for v in event[a]] for a in arms}
            inputs.append((i,r,seq))
            jobs.update((ds,s,r["gold"],r["db"]) for sqls in seq.values() for s in sqls)
    system=frozen_system()
    cache=pickle.loads((ARCHIVE/"candidate_cache.pkl").read_bytes())
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v["error"])
    for job in jobs:
        if not job[1]:
            cache[job]=empty
    records=select_rows(ds,inputs,jobs,arms,cache,{ds:{"S":system}})
    todo={("train",ds,r["db"],s,r["gold"]) for r in records for a in arms for s in [r["arms"][a]["chosen"]] if s}
    with ProcessPoolExecutor(6) as pool:
        grades=dict(pool.map(score_job,sorted(todo),chunksize=2))
    flags=defaultdict(list); covers=defaultdict(list); pairs=Counter(); edges=Counter();kinds=Counter()
    delivered=[]; baseline=[]; slot_peer=[];slot_own=[];changed=0
    for (i,row,seq),r in zip(inputs,records):
        t=traces[r["did"]][r["tid"]]
        msg=[k for k in range(3) if t["peer"][k]["borrowed"]]
        delivered.append(bool(msg))
        for k in msg:
            v=t["peer"][k];edges[f"{v['source']}->{k}"]+=1;kinds[v["borrowed"][0]["kind"]]+=1
            changed+=v["sql"]!=t["own"][k]["sql"]
        baseline.append(refs[i]["after"]["ts"])
        for a in arms:
            s=r["arms"][a]["chosen"]
            flags[a].append(bool(s) and grades["train",ds,r["db"],s,r["gold"]]["ts"])
            repaired=r["arms"][a]["slots"]
            packets=[cache[ds,raw,r["gold"],r["db"]]["value"] for raw in seq[a]]
            ok=[bool(s) and p["labels"][s]["normal"]["ts"] for s,p in zip(repaired,packets)]
            covers[a].append(any(ok))
            (slot_peer if a=="peer" else slot_own).extend(ok[k] for k in msg)
            for j,k in combinations(range(3),2):
                if ok[j] or ok[k]:continue
                u,v=[system._E.get((r["db"],repaired[l])) for l in (j,k)]
                if u and v and u["sig"]==v["sig"]:pairs[a]+=1
            r["arms"][a].update(ok=ok,ts=flags[a][-1])
    def dialogs(vals):
        grouped=defaultdict(list)
        for r,x in zip(records,vals):grouped[r["did"]].append(x)
        return [all(v) for v in grouped.values()]
    report=dict(dialogues=len(ids),turns=len(records),edges=edges,types=kinds,trigger_turns=sum(delivered),receiver_sql_changes=changed,
                receiver_wl=compare(slot_peer,slot_own),qm_wl=compare(flags["peer"],flags["own"]),
                im_wl=compare(dialogs(flags["peer"]),dialogs(flags["own"])),coverage_wl=compare(covers["peer"],covers["own"]),
                wrong_pairs=pairs,scores={a:[sum(v),sum(dialogs(v))] for a,v in [*flags.items(),("official7",baseline)]},
                covered={a:sum(v) for a,v in covers.items()})
    write(H/f"scored_{ds}.json",records);write(H/f"result_{ds}.json",report)
    print(report,flush=True)

if __name__=="__main__":grade(ds)
