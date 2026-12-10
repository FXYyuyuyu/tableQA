"""Audit where the original e520 trigger transfers to the published candidate pool."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from generate520 import HERE, EXPS, CORE, execute, groups, read

def audit(ds):
    rows = read(EXPS / "e273_select_train" / f"cache_dev_e335ng_{ds[0]}.json")
    original = read(HERE / f"plan_dev_{ds}.json")
    records = defaultdict(list)
    for row in rows:
        records[row["did"]].append(row)
    def first(dialogue):
        for r in dialogue[1:]:
            pool = [c["raw"] or "" for c in r["cands"][:7]]
            assert len(pool) == 7
            ranked = groups(ds,r["db"],pool,CORE)[:2]
            if (len(ranked) == 2 and len(ranked[1]) >= 2 and len(ranked[0])-len(ranked[1]) <= 1
                and all(execute(ds,r["db"],pool[g[0]])[0] == "ok" for g in ranked)):
                return r["tid"]
        return None
    with ThreadPoolExecutor(8) as pool:
        published = dict(zip(records,pool.map(first,records.values())))
    same = sorted(i for i,p in original.items() if published[i] == p["first"])
    counters = {
        "e520":len(original),
        "published":sum(v is not None for v in published.values()),
        "same_first_trigger":len(same),
    }
    return dict(counts=counters,same_first_trigger_ids=same,published_first_trigger=published)

if __name__=="__main__":
    output = HERE / "full_stack"
    output.mkdir(exist_ok=True)
    for ds in ("sparc","cosql"):
        result = audit(ds)
        (output / f"routing_{ds}.json").write_text(json.dumps(result,indent=2))
        print(ds,result["counts"],flush=True)
