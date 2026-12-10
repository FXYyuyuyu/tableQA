"""Replace only P7 on top of the published e422 seven-chain candidate views."""
from functools import lru_cache
import shutil

from score_dev520 import ARMS, HERE, dev, read, score

SLOT = 6


def full_views(rows, formal, ds, selector, r4, *, branch_dir=HERE, arms=ARMS, keep=tuple(range(7))):
    from uncast import uncast

    plan = read(branch_dir / f"plan_dev_{ds}.json")
    events = {}
    for did, item in plan.items():
        branch = read(branch_dir / "dev" / ds / f"{did}.json")
        assert branch["did"] == did and branch["db"] == item["db"]
        assert [t["tid"] for t in branch["turns"]] == list(range(item["first"],item["turns"]))
        events.update({(did,t["tid"]):t["arms"] for t in branch["turns"]})
    # Both views of the published system have distinct, previously prepared SQL.
    # For a new P7 SQL only, apply the same preparation as e396.
    @lru_cache(None)
    def prepare(sql, db):
        repaired = selector.rep(sql,db)
        core = uncast(r4.get((repaired,db),repaired))
        _, (proxy,hit) = selector._prep_one((sql,db))
        return (dict(raw=sql,sql=proxy,r4=hit,slot=SLOT),
                dict(raw=repaired,sql=core,r4=(repaired,db) in r4,slot=SLOT))

    result = dict(typed_select=(rows,formal),archive=(rows,formal))
    for arm in arms[1:]:
        views = ([],[])
        for proxy,core in zip(rows,formal):
            key = proxy["did"],proxy["tid"]
            event = events.get(key)
            if event is not None:
                pool = event[arm]["sqls"]
                assert [proxy["cands"][k]["raw"] or "" for k in keep[:-1]] == [pool[k] or "" for k in keep[:-1]] or branch_dir == HERE
            if len(keep) < 7:
                proxy,core = [dict(row,cands=[row["cands"][k] for k in keep]) for row in (proxy,core)]
            if event is None:
                views[0].append(proxy)
                views[1].append(core)
                continue
            assert len(event[arm]["sqls"]) == 7 and len(proxy["cands"]) == len(core["cands"]) == len(keep)
            assert proxy["cands"][-1]["slot"] == core["cands"][-1]["slot"] == SLOT
            sql = event[arm]["sqls"][SLOT] or ""
            if sql == proxy["cands"][-1]["raw"]:
                views[0].append(proxy)
                views[1].append(core)
                continue
            candidates = prepare(sql,proxy["db"])
            for view,original in enumerate((proxy,core)):
                slots = original["cands"].copy()
                slots[-1] = candidates[view]
                views[view].append(dict(original,cands=slots))
        result[arm] = views
    return result


if __name__ == "__main__":
    output = HERE / "full_stack"
    output.mkdir(exist_ok=True)
    cache = output / "work_cache.pkl"
    if not cache.exists():
        shutil.copy2(HERE / "evaluation" / "work_cache.pkl",cache)
    score(output,candidate_views=full_views,reference="full")
