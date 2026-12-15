"""Paired changes on actual dev trajectories after prefix verification."""

from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "e548b_public_context"


def read(path):
    return json.loads(path.read_text())


def load(directory, ds):
    run = 3 if directory == BASE else int((directory / "verified").read_text())
    calls = read(directory / f"calls{run}_{ds}.json")
    out = (
        HERE / f"dual_eval{run}"
        if directory == HERE / "dual"
        else directory / f"eval{run}"
    )
    rows = read(out / f"paired_dev_{ds}.json")
    return calls, rows


def compare(ds, reference, variant):
    old, rows = load(reference, ds)
    new, changed = load(variant, ds)
    plans = read(variant / "blind_{}.json".format(ds))
    assert old.keys() == new.keys() and len(rows) == len(changed)
    result = Counter()
    cases = {}
    previous = {}
    im = {}
    for a, b in zip(rows, changed):
        d, t = b["did"], b["tid"]
        k = f"{d}.{t}"
        assert (a["did"], a["tid"]) == (d, t)
        assert a["coverage"]["six"] == b["coverage"]["six"]
        pair = [row["labels"]["witness"]["ts"] for row in (a, b)]
        im[d] = [x and y for x, y in zip(im.get(d, [True, True]), pair)]
        if k in new:
            left, right = old[k]["witness"], new[k]["witness"]
            assert previous[d] == right["previous"] and left["hint"] == right["hint"]
            result["swapped"] += left["selected"] != right["selected"]
            result["prefix"] += left["previous"] != right["previous"]
            result["p7_sql"] += left["sql"] != right["sql"]
            result["outside"] += plans[k]["rank"] > 32 and plans[k]["changed"]
            for name, check in [
                ("p7", lambda x: x["coverage"]["witness"][-1]),
                ("pool", lambda x: any(x["coverage"]["witness"])),
                ("qm", lambda x: x["labels"]["witness"]["ts"]),
            ]:
                if check(a) != check(b):
                    result[name + ("_win" if check(b) else "_loss")] += 1
                    cases.setdefault(k, dict(db=b["db"]))[name] = int(check(b)) - int(
                        check(a)
                    )
        else:
            assert a["sql"]["witness"] == b["sql"]["witness"]
        previous[d] = b["sql"]["witness"]
    for d, (before, after) in im.items():
        if before != after:
            result["im_win" if after else "im_loss"] += 1
    return dict(counts=result, cases=cases)


if __name__ == "__main__":
    report = {}
    for name, ref, variant in [
        ("dual", BASE, HERE / "dual"),
        ("context", BASE, HERE),
        ("interaction", HERE / "dual", HERE),
    ]:
        report[name] = {}
        for ds in ("sparc", "cosql"):
            data = compare(ds, ref, variant)
            report[name][ds] = data
            print(name, ds, data["counts"])
    (HERE / "paired.json").write_text(json.dumps(report, indent=2))
