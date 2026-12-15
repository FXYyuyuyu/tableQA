"""Post-retrieval diagnostics. Never imported by generation."""

from random import Random
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from decision import HERE, r, index, aligned, exp, parse_one

schema = {d["db_id"]: d for d in r.g.read(HERE.parents[2] / "data/sparc/tables.json")}


@lru_cache(None)
def direction(db, sql):
    """Only assign projected join side when the schema declares a unique FK link."""
    if not r.shape(sql):
        return None
    root = parse_one(sql, read="sqlite")
    tables = list(root.find_all(exp.Table))
    if len(tables) != 2 or len(list(root.find_all(exp.Select))) != 1:
        return None
    aliases = {t.alias_or_name.lower(): t.name.lower() for t in tables}
    if len(set(aliases.values())) != 2:
        return None
    data = schema[db]
    columns = [
        (data["table_names_original"][tid].lower(), name.lower())
        for tid, name in data["column_names_original"]
    ]

    def resolve(col):
        if col.table:
            return aliases.get(col.table.lower()), col.name.lower()
        matches = [t for t in aliases.values() if (t, col.name.lower()) in columns]
        if len(matches) == 1:
            return matches[0], col.name.lower()
        return None, col.name.lower()

    sides = {
        resolve(col)[0]
        for field in root.expressions
        for col in field.find_all(exp.Column)
    }
    if len(sides) != 1 or None in sides:
        return None
    for join in root.args.get("joins", []):
        on = join.args.get("on")
        if not isinstance(on, exp.EQ) or not all(
            isinstance(c, exp.Column) for c in [on.left, on.right]
        ):
            continue
        keys = {resolve(on.left), resolve(on.right)}
        for fk, pk in data["foreign_keys"]:
            if {columns[fk], columns[pk]} == keys:
                return "fk" if columns[fk][0] in sides else "pk"
    return None


def evaluate():
    rows = r.g.read(HERE / "blind.json")
    examples, _ = index()
    groups = defaultdict(lambda: defaultdict(Counter))
    by_db = defaultdict(Counter)
    methods = list(next(iter(rows.values()))["ids"])
    # Restore the recorded permutation, including targets outside the main taxonomy.
    rng = Random(550)
    from decision import STATUS

    answers = {}
    for k, v in STATUS.items():
        if v == "usable":
            ids = [0, 1]
            rng.shuffle(ids)
            answers[k] = ids.index(0)
    for key, row in rows.items():
        i = int(key)
        pos, neg, _, _, _ = examples[i]
        decision = row["decision"]
        # Decode randomized orientation only after ranking is frozen.
        gold = answers[key]
        if decision:
            assert aligned(decision, pos, neg) == gold
        tests = {"all": decision}
        for name, field, values in [
            ("keep_drop", "range", {"preserve", "drop"}),
            ("append_replace", "edit", {"extend", "replace"}),
            ("projection", "output", None),
            ("grain", "grain", None),
            ("count", "count", None),
        ]:
            if field in decision and (not values or set(decision[field]) == values):
                tests[name] = {field: decision[field]}
        if "rank" in decision or "direction" in decision:
            tests["ranking"] = {
                k: decision[k] for k in ("rank", "direction") if k in decision
            }

        def role(j):
            item = r.bank[j]
            first = direction(item["db"], item["gold"])
            second = (
                direction(item["db"], item["model_sql"]) if examples[j][1] else None
            )
            return first, second

        if set(role(i)) == {"fk", "pk"}:
            pair = list(role(i))
            if gold:
                pair.reverse()
            tests["relation"] = {"side": pair}
        for name, axes in tests.items():
            for method, j in row["ids"].items():
                p, n = examples[j][:2]
                if name == "relation":
                    a, b = role(j)
                    p = {"side": a}
                    n = {"side": b} if n else {}
                choice = aligned(axes, p, n)
                outcome = (
                    "unknown"
                    if choice is None
                    else "correct"
                    if choice == gold
                    else "conflict"
                )
                groups[name][method][outcome] += 1
                if name == "all":
                    by_db[row["db"]][method] += int(outcome == "correct") - int(
                        outcome == "conflict"
                    )
    for name in (
        "keep_drop",
        "projection",
        "append_replace",
        "grain",
        "count",
        "ranking",
        "relation",
    ):
        print(
            name,
            [
                (
                    groups[name][m]["correct"],
                    groups[name][m]["conflict"],
                    groups[name][m]["unknown"],
                )
                for m in methods
            ],
        )
    for m in methods[-2:]:
        diffs = np.array([d[m] - d["e549"] for d in by_db.values()])
        draws = np.random.default_rng(550).choice(diffs, (20000, len(diffs))).sum(1)
        print(
            m,
            "database bootstrap net vs e549",
            diffs.sum(),
            np.percentile(draws, [2.5, 97.5]),
        )
    r.g.write(HERE / "diagnostics.json", groups)


if __name__ == "__main__":
    evaluate()
