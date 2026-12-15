"""After prefix verification, score P7, submitted predictions and whole dialogs."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

H = Path(__file__).resolve().parent
OLD = H.parent / "e548b_public_context"


def read(path):
    return json.loads(path.read_text())


def paired(changes):
    wins = changes.count(1)
    losses = changes.count(-1)
    n = len(changes)
    if not n:
        return {"n": 0}
    samples = np.random.default_rng(551).multinomial(
        n, [wins / n, losses / n, 1 - (wins + losses) / n], size=50000
    )
    bounds = np.percentile((samples[:, 0] - samples[:, 1]) * 100 / n, [2.5, 97.5])
    return dict(
        n=n,
        wins=wins,
        losses=losses,
        delta=100 * (wins - losses) / n,
        ci=bounds.tolist(),
        p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
    )


def evaluate(ds, n, combined):
    calls = read(H / f"calls{n}_{ds}.json")
    old = read(OLD / f"calls3_{ds}.json")
    assert old.keys() == calls.keys()
    base = read(OLD / "eval3" / f"paired_dev_{ds}.json")
    rows = read(H / f"eval{n}" / f"paired_dev_{ds}.json")
    src = read(H.parent / "e273_select_train" / f"cache_dev_e335ng_{ds[0]}.json")
    plans = read(H.parent / "e546_public_p7" / f"plan_dev_{ds}.json")
    assert len(src) == len(base) == len(rows)
    metrics = defaultdict(list)
    dialogs = defaultdict(list)
    cases = {}
    counts = Counter()
    usage = defaultdict(Counter)
    for a, b, q in zip(base, rows, src):
        did, t = a["did"], a["tid"]
        assert all((v["did"], v["tid"]) == (did, t) for v in (b, q))
        k = f"{did}.{t}"
        for arm in ["archive", "six"]:
            assert all(
                a[name][arm] == b[name][arm] for name in ("sql", "labels", "coverage")
            )
        left, right = [int(row["labels"]["witness"]["ts"]) for row in (a, b)]
        six = int(b["labels"]["six"]["ts"])
        dialogs[did].append((six, left, right))
        metrics["qm"].append(right - left)
        metrics["qm_six"].append(right - six)
        if k not in calls:
            assert a["sql"]["witness"] == b["sql"]["witness"]
            continue
        before, after = old[k]["witness"], calls[k]["witness"]
        assert before["selected"] == after["selected"] and len(after["selected"]) == 4
        for name, directory, item in [("e548b", OLD, before), ("e551", H, after)]:
            record = read(directory / "requests" / ds / (item["request"] + ".json"))
            usage[name].update(
                {f: record["usage"][f] for f in ("prompt_tokens", "completion_tokens")}
            )
            usage[name][record["finish"]] += 1
        assert (
            a["coverage"]["witness"][:6]
            == b["coverage"]["witness"][:6]
            == b["coverage"]["six"]
        )
        pool = [c["sql"] for c in q["cands"][:6]]
        reps = plans[did]["sites"][str(t)]["options"]
        # A cluster member may fail TS even if it agrees on the original instance.
        eligible = sum(b["coverage"]["six"][pool.index(sql)] for sql in reps)
        counts[f"representatives_{eligible}"] += 1
        counts["prefix_changed"] += after["previous"] != before["previous"]
        counts["p7_sql_changed"] += after["sql"] != before["sql"]
        counts["submission_changed"] += a["sql"]["witness"] != b["sql"]["witness"]
        p7 = [int(row["coverage"]["witness"][-1]) for row in (a, b)]
        flip = p7[1] - p7[0]
        counts["p7_before"] += p7[0]
        counts["p7_after"] += p7[1]
        metrics["p7"].append(flip)
        metrics["coverage"].append(
            int(any(b["coverage"]["witness"])) - int(any(a["coverage"]["witness"]))
        )
        if eligible == 1:
            metrics["decisive_p7"].append(flip)
            metrics["decisive_submit"].append(right - left)
        if left != right or flip:
            cases[k] = dict(
                db=b["db"],
                question=q["q"],
                six_correct=sum(b["coverage"]["six"]),
                contrast=eligible,
                axes=after["state"]["dispute"],
                p7=flip,
                qm=right - left,
                old=a["sql"]["witness"],
                new=b["sql"]["witness"],
            )
    im_flips = {}
    success = Counter()
    for did, turns in dialogs.items():
        six, left, right = [int(all(values)) for values in zip(*turns)]
        metrics["im"].append(right - left)
        metrics["im_six"].append(right - six)
        if left != right:
            im_flips[did] = right - left
        for i, name in enumerate(["six", "e548b", "e551"]):
            success[name + "_qm"] += sum(v[i] for v in turns)
            success[name + "_im"] += all(v[i] for v in turns)
    for key, values in metrics.items():
        combined[key].extend(values)
    return dict(
        success=success,
        counts=counts,
        usage=usage,
        im_flips=im_flips,
        cases=cases,
        metrics={k: paired(v) for k, v in metrics.items()},
    )


if __name__ == "__main__":
    n = int((H / "verified").read_text())
    combined = defaultdict(list)
    report = {ds: evaluate(ds, n, combined) for ds in ("sparc", "cosql")}
    report["pooled"] = {k: paired(v) for k, v in combined.items()}
    (H / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for ds in ("sparc", "cosql"):
        print(ds, report[ds]["success"], report[ds]["counts"], report[ds]["im_flips"])
    print(report["pooled"])
