import sys

"""Join frozen decisions with evaluation labels at the dialogue level."""
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

H = Path(__file__).resolve().parent
OLD = H.parent / "e548b_public_context"

ROOT = H
if "dual" in sys.argv:
    H = ROOT / "dual"


def read(path):
    return json.loads(path.read_text())


def paired(differences, total):
    wins, losses = differences.count(1), differences.count(-1)
    n = len(differences)
    sampled = np.random.default_rng(549).multinomial(
        n, [wins / n, losses / n, (n - wins - losses) / n], 50000
    )
    return dict(
        wins=wins,
        losses=losses,
        delta_pp=round(100 * (wins - losses) / total, 3),
        im_ci_pp=list(
            np.round(
                np.percentile((sampled[:, 0] - sampled[:, 1]) * 100 / n, [2.5, 97.5]), 3
            )
        ),
    )


def report(ds, run):
    blind = read(H / f"blind_{ds}.json")
    old = read(OLD / "eval3" / f"paired_dev_{ds}.json")
    new = read(
        (ROOT / f"dual_eval{run}" if "dual" in sys.argv else H / f"eval{run}")
        / f"paired_dev_{ds}.json"
    )
    old_calls = read(OLD / f"calls3_{ds}.json")
    calls = read(H / f"calls{run}_{ds}.json")
    assert old_calls.keys() == calls.keys() and len(old) == len(new)
    turns = defaultdict(list)
    changes = []
    arms = ["six", "archive", "e548b", "e550"]
    counts = Counter()
    by_match = defaultdict(Counter)
    usage = defaultdict(Counter)
    for a, b in zip(old, new):
        d, t = a["did"], a["tid"]
        k = f"{d}.{t}"
        assert (d, t) == (b["did"], b["tid"])
        assert all(a["sql"][s] == b["sql"][s] for s in arms[:2])
        scores = [a["labels"][s]["ts"] for s in arms[:2] + ["witness"]] + [
            b["labels"]["witness"]["ts"]
        ]
        turns[d].append(scores)
        if k in calls:
            x, y = (c[k]["witness"] for c in (old_calls, calls))
            assert (
                x["selected"][:3] == y["selected"][:3] or x["previous"] != y["previous"]
            )
            for label, item in [("e548b", x), ("e550", y)]:
                filename = item["request"] + ".json"
                path = next(
                    root / "requests" / ds / filename
                    for root in (H, OLD, ROOT, ROOT.parent / "e549_pair")
                    if (root / "requests" / ds / filename).exists()
                )
                request = read(path)
                for field in ("prompt_tokens", "completion_tokens"):
                    usage[label][field] += request["usage"][field]
                usage[label][request["finish"]] += 1
            if blind[k]["changed"]:
                similarity = blind[k]["rank"]
                group = "outside" if similarity > 32 else "inside"
                bucket = by_match[group]
                bucket["sites"] += 1
                for metric, before, after in [
                    ("p7", a["coverage"]["witness"][-1], b["coverage"]["witness"][-1]),
                    ("submit", scores[2], scores[3]),
                ]:
                    bucket[metric + "_win"] += int(after and not before)
                    bucket[metric + "_loss"] += int(before and not after)
            counts["prefix_change"] += x["previous"] != y["previous"]
            counts["fourth_change"] += x["selected"][-1] != y["selected"][-1]
            counts["p7_sql_change"] += x["sql"] != y["sql"]
            counts["submission_change"] += a["sql"]["witness"] != b["sql"]["witness"]
            for tag, row in [("old", a), ("new", b)]:
                counts[tag + "_p7"] += row["coverage"]["witness"][-1]
                counts[tag + "_pool"] += any(row["coverage"]["witness"])
        if scores[2] != scores[3]:
            changes.append([k, b["db"], int(scores[3]) - int(scores[2])])
    im = {d: np.all(v, axis=0).astype(int) for d, v in turns.items()}
    qm = np.array([v for group in turns.values() for v in group], dtype=int)
    totals = np.array(list(im.values()))
    result = dict(dialogues=len(im), questions=len(qm), counts=counts, flips=changes)
    result["correct"] = {
        name: [int(qm[:, i].sum()), int(totals[:, i].sum())]
        for i, name in enumerate(arms)
    }
    for i, name in enumerate(arms[:-1]):
        diff = (qm[:, 3] - qm[:, i]).tolist()
        result[name] = dict(
            qm=[diff.count(1), diff.count(-1)],
            im=paired((totals[:, 3] - totals[:, i]).tolist(), len(im)),
            im_flips={d: int(v[3] - v[i]) for d, v in im.items() if v[3] != v[i]},
        )
    reach = Counter()
    for d, rows in turns.items():
        first = next(
            (t for t in range(len(rows)) if blind.get(f"{d}.{t}", {}).get("changed")),
            None,
        )
        if first is None:
            continue
        error = next((t for t, row in enumerate(rows) if not row[2]), None)
        if error is None:
            reach["correct"] += 1
        elif first > error:
            reach["too_late"] += 1
        elif first == error:
            reach["at_error"] += 1
        else:
            reach["before_error"] += 1
    result["reach"] = reach
    result["by_match"] = by_match
    result["usage"] = usage
    return result


if __name__ == "__main__":
    run = (H / "verified").read_text().strip()
    results = {ds: report(ds, run) for ds in ["sparc", "cosql"]}
    (H / "results.json").write_text(json.dumps(results, indent=2))
    print(results)
