"""Compare pre-repair P7 execution to both original cluster representatives."""

import sys
from collections import Counter, defaultdict
from report import H, OLD, read, json, paired

sys.path.insert(0, str(H.parent / "e479_constraint_sharing"))
from common479 import signature


def inspect(ds, n, combined):
    audit = read(H / f"frames_{ds}.json")
    before = read(OLD / f"calls3_{ds}.json")
    after = read(H / f"calls{n}_{ds}.json")
    rows = read(OLD / "eval3" / f"paired_dev_{ds}.json")
    src = read(H.parent / "e273_select_train" / f"cache_dev_e335ng_{ds[0]}.json")
    plans = read(H.parent / "e546_public_p7" / f"plan_dev_{ds}.json")
    counts = defaultdict(Counter)
    for row, q in zip(rows, src):
        d, t, db = row["did"], str(row["tid"]), row["db"]
        key = f"{d}.{t}"
        if key not in audit:
            continue
        pool = [c["sql"] for c in q["cands"][:6]]
        reps = plans[d]["sites"][t]["options"]
        labels = [row["coverage"]["six"][pool.index(sql)] for sql in reps]
        if sum(labels) != 1:
            continue
        sigs = [signature(ds, db, sql) for sql in reps]
        assert sigs[0] != sigs[1] and None not in sigs
        matches = []
        for arm, calls in [("A", before), ("B", after)]:
            sql = calls[key]["witness"]["sql"]
            sig = signature(ds, db, sql) if sql else None
            outcome = "other"
            if sig in sigs:
                outcome = "right" if labels[sigs.index(sig)] else "wrong"
            matches.append(outcome)
            counts[arm][outcome] += 1
        counts["transition"][" -> ".join(matches)] += 1
        combined.append(int(matches[1] == "right") - int(matches[0] == "right"))
    return counts


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else int((H / "verified").read_text())
    paired_matches = []
    results = {ds: inspect(ds, n, paired_matches) for ds in ("sparc", "cosql")}
    results["pooled"] = paired(paired_matches)
    print(results)
    (H / f"alignment{n}.json").write_text(json.dumps(results, indent=2))
