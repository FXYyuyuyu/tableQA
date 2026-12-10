"""Route identical archived prefixes to attribute missed opportunities without regenerating."""
from collections import Counter
from functools import lru_cache
from run523 import H,base,obs,targeted
rosters={"P157":(0,4,6),"P167":(0,5,6),"P732":(6,2,1)}
import sys

def census(ds):
    base.relevance=obs.relevance
    facts=lru_cache(None)(obs.facts)
    scores=base.read(H/f"rows_full_{ds}.json")
    meta=base.read(H.parent/"e383_baseline_interface"/f"pool_{ds}_scoped_values.json")
    counts={a:Counter() for a in rosters}
    import json
    raw={}
    with (H.parent/"e392_history_factorial"/f"dialogs_{ds}.jsonl").open() as stream:
        for d in map(json.loads,stream):
            for t in d["turns"]:
                raw[d["did"],t["tid"]]=[x["pred_sql"] or "" for x in t["arms"]["independent"]["chains"]]
    for i,(s,r) in enumerate(zip(scores,meta)):
        if r["tid"]==0:
            alive={a:True for a in rosters}
            continue
        last=meta[i-1]
        assert last["did"]==r["did"] and len(scores)==len(meta)
        for a,slots in rosters.items():
            c=counts[a];c["followups"]+=1
            alive[a]&=bool(scores[i-1]["arms"][a]["label"]["ts"])
            miss=not s["arms"][a]["label"]["ts"]
            prior=[dict(facts=facts(ds,last["db"],raw[last["did"],last["tid"]][k],last['q']),borrowed=[]) for k in slots]
            flags=scores[i-1]["arms"][a]["ok"]
            c["prev_correct_and_wrong"]+=any(flags) and not all(flags)
            c["first_error"]+=alive[a] and miss
            q=r["q"].rsplit("|",1)[-1].strip()
            for name,edges in (("strict",base.route(prior,q)),("targeted",targeted(prior,q)),
                               ("clarification",targeted(prior,r["q"]))):
                if not edges:continue
                c[name+"_triggers"]+=1
                c[name+"_first_error"]+=alive[a] and miss
                c[name+"_otherwise_correct_turn"]+=not miss
                c[name+"_donor_correct_receiver_wrong_turns"]+=any(flags[j] and not flags[k] for k,(j,f) in edges.items())
    base.write(H/f"gates_{ds}.json",counts)

if __name__=="__main__":census(sys.argv[1])
