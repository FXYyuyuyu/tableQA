from collections import Counter, defaultdict
from context import H, OLD, g, inputs, build

for ds in ("sparc", "cosql"):
    calls, plans = inputs(ds)
    blind = {
        k: build(ds, k, plans, v["witness"], v["witness"]["previous"])
        for k, v in calls.items()
    }
    g.write(H / f"frames_{ds}.json", blind)
    common = Counter()
    dispute = Counter()
    counts = Counter()
    for f in blind.values():
        common.update(f["common"].keys())
        dispute.update(f["dispute"])
        counts["history_parsed"] += "sql" not in f["history"]
        counts["pair_parsed"] += all(
            "sql" not in option["fields"] for option in f["alternatives"]
        )
        counts["multi"] += len(f["dispute"]) >= 2
        counts["dependent"] += (
            len(set(f["dispute"]) & {"granularity", "operation", "projection"}) >= 2
        )
        counts["overlap"] += bool(f["overlap"])
    rows = g.read(OLD / "eval3" / f"paired_dev_{ds}.json")
    groups = defaultdict(list)
    miss = []
    for row in rows:
        groups[row["did"]].append(row)
        k = f"{row['did']}.{row['tid']}"
        if k not in blind:
            continue
        assert (
            row["tid"]
            and groups[row["did"]][-2]["sql"]["witness"]
            == calls[k]["witness"]["previous"]
        )
        ok = row["labels"]["witness"]["ts"]
        has = any(row["coverage"]["six"])
        counts["pool_has"] += has
        counts["p7_wrong_with_solution"] += has and not row["coverage"]["witness"][-1]
        if has and not ok:
            miss.append(k)
    opportunities = []
    for d, dialogue in groups.items():
        errors = [
            f"{d}.{v['tid']}" for v in dialogue if not v["labels"]["witness"]["ts"]
        ]
        touched = any(k.startswith(d + ".") for k in blind)
        counts["correct_exposed"] += not errors and touched
        if errors and errors[0] in blind:
            counts["first_error_trigger"] += 1
            counts["first_error_with_solution"] += errors[0] in miss
        if errors and all(k in blind for k in errors):
            counts["all_errors_trigger"] += 1
            if all(k in miss for k in errors):
                opportunities.append(d)
    result = dict(
        counts=counts,
        common=common,
        dispute=dispute,
        miss=miss,
        opportunities=opportunities,
    )
    print(ds, result)
    g.write(H / f"audit_{ds}.json", result)
