"""Control for preferred answer directions using only other training databases."""

from random import Random
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
status = json.loads((root.parent / "e549_pair" / "bank.json").read_text())
rows = json.loads((root / "blind.json").read_text())
rng = Random(550)
answers = {}
counts = defaultdict(Counter)
local = defaultdict(Counter)
for key, value in status.items():
    if value != "usable":
        continue
    ids = [0, 1]
    rng.shuffle(ids)
    answer = ids.index(0)
    answers[key] = answer
    row = rows[key]
    for axis, pair in row["decision"].items():
        field = (axis, tuple(sorted(pair)))
        counts[field][pair[answer]] += 1
        local[row["db"], field][pair[answer]] += 1
results = Counter()
for key, row in rows.items():
    votes = set()
    for axis, pair in row["decision"].items():
        field = (axis, tuple(sorted(pair)))
        summary = counts[field] - local[row["db"], field]
        a, b = (summary[v] for v in pair)
        if a != b:
            votes.add(int(b > a))
    if len(votes) != 1:
        results["unknown"] += 1
    else:
        results["correct" if answers[key] in votes else "conflict"] += 1
print(results)
print("unrepresented", sum(not v["decision"] for v in rows.values()))
print("outside", sum(v["rank"] > 32 for v in rows.values()))
for method, stats in json.loads((root / "offline.json").read_text())["overall"].items():
    total = stats["correct"] + stats["conflict"]
    print(
        method,
        [round(100 * j / stats["n"], 2) for j in (stats["hit"], total)],
        round(stats["correct"] * 100 / total, 2),
        round(stats["conflict"] * 100 / total, 2),
    )

from decision import aligned, index

examples, _ = index()
for name in ("dual", "context"):
    split = Counter()
    for key, row in rows.items():

        def direction(method):
            i = row["ids"][method]
            pos, neg = examples[i][:2]
            pred = aligned(row["decision"], pos, neg)
            if pred is None:
                return "abstain"
            return "win" if pred == answers[key] else "loss"

        split[direction("e549"), direction(name)] += 1
    print(name, split)
