"""Shared decision context. No evaluation data is loaded here."""

import hashlib
import json
import sys
from pathlib import Path
from sqlglot import parse_one, exp

H = Path(__file__).resolve().parent
E = H.parent
OLD = E / "e548b_public_context"
sys.path.insert(0, str(OLD))
from retrieve import g
from state547 import parts

AXES = ("subject", "scope", "granularity", "operation", "projection", "ordering")


def describe(ds, db, sql):
    raw = {"sql": sql}
    try:
        root = parse_one(sql, read="sqlite")
        if (
            not isinstance(root, exp.Select)
            or root.find(exp.Window)
            or root.find(exp.CTE)
        ):
            return raw
        p = parts(ds, db, sql)
        nested = len(list(root.find_all(exp.Select))) > 1
        if "unresolved_sql" in p and nested and root.args.get("where"):
            # Bind outer columns separately when only the filter contains a subquery.
            # Preserve aliases if the inner query could refer to an outer alias.
            outer = root.copy()
            outer.set("where", None)
            if not outer.find(exp.Subquery) and not any(
                t.alias for t in outer.find_all(exp.Table)
            ):
                shell = parts(ds, db, outer.sql(dialect="sqlite"))
                if "unresolved_sql" not in shell:
                    p = dict(
                        shell,
                        where=root.args["where"].this.sql(
                            dialect="sqlite", normalize=True
                        ),
                    )
        if "unresolved_sql" in p:
            # Preserve all nested bindings and alias declarations in their original parent clause.
            def sqltext(node):
                return node.sql(dialect="sqlite") if node is not None else ""

            source = root.args.get("from_")
            if source is None or root.args.get("qualify"):
                return raw
            scope = root.args.get("where")
            source_text = " ".join(
                sqltext(x) for x in [source, *root.args.get("joins", [])]
            )
            if (
                isinstance(source.this, exp.Table)
                and not source.this.alias
                and not root.args.get("joins")
            ):
                source_text = source.this.name.lower()
            p = dict(
                tables=[source_text],
                joins=[],
                where=sqltext(scope.this) if scope else "",
                having=sqltext(root.args["having"].this)
                if root.args.get("having")
                else "",
                group=[sqltext(x) for x in root.args["group"].expressions]
                if root.args.get("group")
                else [],
                display=[sqltext(x) for x in root.expressions],
                distinct=bool(root.args.get("distinct")),
                order=[sqltext(x) for x in root.args["order"].expressions]
                if root.args.get("order")
                else [],
                limit=sqltext(root.args.get("limit")),
                offset=sqltext(root.args.get("offset")),
            )
        # Count each aggregate once, even if repeated in ORDER BY or HAVING.
        aggregates = set()
        for agg in root.find_all(exp.AggFunc):
            if agg.find_ancestor(exp.Select) is root:
                aggregates.add(agg.sql(dialect="sqlite", normalize=True))
        # Use the same physical column bindings for aggregate arguments as for outputs.
        operation = set()
        for fragment in p["display"]:
            expr = parse_one("SELECT " + fragment, read="sqlite")
            operation.update(
                a.sql(dialect="sqlite", normalize=True)
                for a in expr.find_all(exp.AggFunc)
            )
        if nested or p["having"] or len(operation) != len(aggregates):
            operation = aggregates
        grain = (
            "by " + ", ".join(p["group"])
            if p["group"]
            else "global"
            if aggregates
            else "detail"
        )
        if p["distinct"]:
            grain += "; DISTINCT output"
        subject = ", ".join(p["tables"])
        if p["joins"]:
            subject += " ON " + " AND ".join(render(j) for j in p["joins"])
        scope = render(p["where"]) if p["where"] else "unfiltered"
        if p["having"]:
            scope += " HAVING " + render(p["having"])
        ordering = " ".join(
            filter(None, [", ".join(p["order"]), p["limit"], p["offset"]])
        )
        return dict(
            subject=subject,
            scope=scope,
            granularity=grain,
            operation=", ".join(sorted(operation)) or "none",
            projection=p["display"],
            ordering=ordering or "none",
        )
    except Exception:
        return raw


def render(value):
    if isinstance(value, dict):
        op, children = next(iter(value.items()))
        return "(" + (" " + op.upper() + " ").join(render(c) for c in children) + ")"
    if isinstance(value, list):
        return ", ".join(value)
    return str(value)


def frame(ds, db, key, previous, options, legacy):
    d, t = key.split(".")
    # Bind the original e520 blinded sample to its own candidate, including reversed pairs.
    reverse = hashlib.sha256(f"520/{ds}/{d}/{t}".encode()).digest()[0] % 2
    ordered = options[::-1] if reverse else options
    head, payload = legacy.rsplit("\n", 1)
    cards = json.loads(payload)["competing_interpretations"]
    history = describe(ds, db, previous)
    a, b = [describe(ds, db, s) for s in ordered]
    common = {}
    if "sql" not in a and "sql" not in b:
        common = {k: a[k] for k in AXES if a[k] == b[k]}
    dispute = [k for k in AXES if k in a and k in b and k not in common]
    alternatives = []
    for state, card in zip((a, b), cards):
        fields = {k: v for k, v in state.items() if k not in common}
        assert dict(common, **fields) == state
        alternatives.append(
            dict(
                fields=fields,
                observed=card["observed"],
                spoken=card.get("spoken_conditions", []),
            )
        )
    overlap = []
    if "projection" in dispute:
        overlap = [v for v in a["projection"] if v in b["projection"]]
    return dict(
        header=head,
        history=history,
        common=common,
        overlap=overlap,
        dispute=dispute,
        alternatives=alternatives,
    )


def lines(fields):
    return "\n".join(
        "  " + k.title() + ": " + render(value) for k, value in fields.items()
    )


def message(data):
    text = [
        data["header"],
        "Shared by both interpretations:",
        lines(data["common"]) or "  No common fields extracted.",
    ]
    if data["overlap"]:
        text.append("  Shared output expressions: " + render(data["overlap"]))
    for label, alt in zip("AB", data["alternatives"]):
        text.append("Interpretation " + label + " (read together with shared fields):")
        if alt["fields"]:
            text.append(lines(alt["fields"]))
        if alt["spoken"]:
            text.append(
                "  Wording matches: " + json.dumps(alt["spoken"], ensure_ascii=False)
            )
        text.append("  Observed: " + json.dumps(alt["observed"], ensure_ascii=False))
    return "\n".join(text)


def inputs(ds):
    calls = g.read(OLD / f"calls3_{ds}.json")
    plans = g.read(E / "e546_public_p7" / f"plan_dev_{ds}.json")
    return calls, plans


def build(ds, k, plans, old, previous):
    d, t = k.split(".")
    return frame(
        ds, plans[d]["db"], k, previous, plans[d]["sites"][t]["options"], old["hint"]
    )
