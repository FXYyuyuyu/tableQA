"""Reconstruct actual lexical positions from each branch's frozen public prefix."""

from decision import HERE, OLD, r

for ds in ("sparc", "cosql"):
    old = r.g.read(OLD / f"calls3_{ds}.json")
    questions = {}
    for row in r.g.read(
        HERE.parent / "e273_select_train" / f"cache_dev_e335ng_{ds[0]}.json"
    ):
        questions.setdefault(row["did"], []).append(row["q"])
    for arm in [HERE, HERE / "dual"]:
        path = arm / f"blind_{ds}.json"
        data = r.g.read(path)
        for key, row in data.items():
            did, t = key.split(".")
            sql = old[key]["witness"]["previous"]
            qs = questions[did][: int(t) + 1]
            anchors = sorted(
                r._toks(" ".join(qs[:-2])) & r._toks(sql.replace("_", " "))
            )
            order = r.lexical(" ".join([*anchors, *qs[-2:]]))
            assert row["selected"][:3] == order[:3]
            row["rank"] = order.index(row["selected"][-1]) + 1
            row["dual_rank"] = order.index(row["dual"]) + 1
        print(
            arm.name,
            ds,
            sum(v["changed"] for v in data.values()),
            sum(v["rank"] > 32 and v["changed"] for v in data.values()),
        )
        r.g.write(path, data)
