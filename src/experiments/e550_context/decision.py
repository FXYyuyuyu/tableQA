"""Leave-one-database-out recovery of anonymous decisions and deployment retrieval."""

import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIR = HERE.parent / "e549_pair"
sys.path.insert(0, str(PAIR))
from pair import OLD as OLD, r
from sqlglot import exp, parse_one

STATUS = r.g.read(PAIR / "bank.json")
CUES = {
    "set": r"of (these|those|them)|among|these|those|them",
    "entity": r"their|its|his|her",
    "single": r"that one|that|it|this one",
    "same": r"same|similarly",
    "replace": r"what about|how about|instead|rather than",
    "append": r"also|as well|include|add|along with",
    "count": r"how many|number of|count",
    "rank": r"most|least|highest|lowest|youngest|oldest|greatest|smallest|largest|top|maximum|minimum",
    "sort": r"order|sort|ranked|ascending|descending",
    "exclude": r"excluding|except|without|other than",
    "per": r"each|per|every",
    "identify": r"which (of|is|one)|who is",
}
GROUPS = {
    "filter": ("range",),
    "all_specific": ("output",),
    "append_replace": ("edit",),
    "grain": ("grain",),
    "count": ("count",),
    "ranking": ("rank", "direction"),
    "relation": ("role",),
    "subject": ("subject",),
    "operation": ("operation",),
    "distinct": ("distinct",),
}


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


@lru_cache(None)
def details(sql):
    if not r.shape(sql):
        return {}
    root = parse_one(sql, read="sqlite")
    fields = [x.unalias() for x in root.expressions]
    tables = list(root.find_all(exp.Table))
    aliases = {tab.alias_or_name.lower(): tab.name.lower() for tab in tables}
    sources = {
        aliases.get(c.table.lower())
        for f in fields
        for c in f.find_all(exp.Column)
        if c.table
    }
    role = None
    # Relative side of a projected join key. Abstain on ambiguous or self joins.
    joins = root.args.get("joins", [])
    if (
        len(tables) == 2
        and len(joins) == 1
        and len(sources) == 1
        and len(set(aliases.values())) == 2
    ):
        on = joins[0].args.get("on")
        if isinstance(on, exp.EQ) and all(
            isinstance(v, exp.Column) for v in (on.left, on.right)
        ):
            keys = {
                aliases.get(v.table.lower()): v.name.lower()
                for v in (on.left, on.right)
            }
            if (
                len(keys) == 2
                and "id" in keys.values()
                and len(set(keys.values())) == 2
            ):
                key = keys.get(next(iter(sources)))
                if key:
                    role = "id_side" if key == "id" else "other_side"
    count = next((c for f in fields for c in f.find_all(exp.Count)), None)
    kind = None
    if count is not None:
        kind = (
            "distinct"
            if isinstance(count.this, exp.Distinct)
            else "star"
            if count.this.is_star
            else "column"
        )
    where = root.args.get("where")
    return dict(
        star=any(f.is_star for f in fields),
        count=kind,
        role=role,
        aggregate=any(f.find(exp.AggFunc) for f in fields),
        terms=frozenset(x.sql(normalize=True) for x in where.this.flatten())
        if where and isinstance(where.this, exp.And)
        else frozenset([where.this.sql(normalize=True)])
        if where
        else frozenset(),
        literals={
            v.name.lower()
            for v in root.find_all(exp.Literal)
            if not isinstance(v.parent, exp.Limit)
        },
    )


@lru_cache(None)
def state(previous, sql):
    p, x = r.shape(previous), r.shape(sql)
    if not p or not x:
        return {}
    d = details(sql)
    prev, now = details(previous)["terms"], d["terms"]
    scope = "change"
    if p["where"] == x["where"]:
        scope = "preserve"
    elif not now:
        scope = "drop"
    elif prev < now:
        scope = "restrict"
    elif now < prev:
        scope = "expand"
    edit = r.op(p["display"], x["display"])
    subject = r.op(p["tables"], x["tables"])
    rank = (
        "top"
        if x["order"] and x["limit"]
        else "order"
        if x["order"]
        else "limit"
        if x["limit"]
        else "none"
    )
    result = dict(
        subject=subject,
        range=scope,
        grain="group" if x["group"] else "global" if d["aggregate"] else "detail",
        operation="count"
        if d["count"]
        else "aggregate"
        if d["aggregate"]
        else "project",
        output="all" if d["star"] else "specific",
        edit=edit,
        rank=rank,
        distinct=x["distinct"],
    )
    if x["order"]:
        result["direction"] = "desc" if " DESC" in x["order"].upper() else "asc"
    for k in ("count", "role"):
        if d[k]:
            result[k] = d[k]
    return result


def language(q, sqls):
    text = q.lower()
    tags = {k for k, v in CUES.items() if re.search(r"\b(?:" + v + r")\b", text)}
    for sql in sqls:
        x = r.shape(sql)
        if not x:
            continue
        for val in details(sql)["literals"]:
            if val and re.search(r"(?<!\w)" + re.escape(val) + r"(?!\w)", text):
                tags.add("value")
        for axis, part in [
            ("output", "display"),
            ("subject", "tables"),
            ("sort_key", "order"),
            ("filter", "scope"),
        ]:
            tokens = words(str(x[part])) - {
                "by",
                "order",
                "desc",
                "asc",
                "id",
                "count",
                "distinct",
                "min",
                "max",
            }
            if any(len(w) > 2 and w in words(text) for w in tokens):
                tags.add(axis)
        if "count" in tags and x["count"]:
            tags.add("count_target")
    return tags


def partition(a, b):
    shared, dispute = {}, {}
    for k in sorted(a.keys() & b.keys()):
        if a[k] == b[k]:
            shared[k] = a[k]
        else:
            dispute[k] = (a[k], b[k])
    return shared, dispute


@lru_cache(None)
def index():
    examples = []
    postings = defaultdict(set)
    for i, row in enumerate(r.bank):
        pos = state(row["prev_sql"], row["gold"])
        sqls = [row["gold"]]
        if STATUS.get(str(i)) == "usable":
            sqls.append(row["model_sql"])
        neg = state(row["prev_sql"], sqls[1]) if len(sqls) > 1 else {}
        common, decision = partition(pos, neg) if neg else (pos, {})
        examples.append((pos, neg, common, decision, language(row["cur_q"], sqls)))
        for k, v in pos.items():
            postings[k, v].add(i)
    return examples, postings


def aligned(decision, pos, neg):
    # An example voting for both orientations is ambiguous, even with a valid pair.
    directions = set()
    for k, (a, b) in decision.items():
        if pos.get(k) not in (a, b):
            continue
        if neg and {pos[k], neg.get(k)} != {a, b}:
            continue
        directions.add(int(pos[k] == b))
    return next(iter(directions)) if len(directions) == 1 else None


def rank(qs, previous, options, exclude=None):
    examples, postings = index()
    anchored = sorted(r._toks(" ".join(qs[:-2])) & r._toks(previous.replace("_", " ")))
    query = " ".join([*anchored, *qs[-2:]])
    ctx, cur = r._toks(query), r._toks(qs[-1])
    eligible = [i for i, row in enumerate(r.bank) if row["db"] != exclude]
    lex = {i: r.jac(ctx, r.bank[i]["_t"]) for i in eligible}
    order = sorted(eligible, key=lambda i: -lex[i])
    top = order[3:32]
    p = r.shape(previous)
    x, y = map(r.shape, options)
    axes = sorted(k for k in x.keys() & y.keys() if x[k] != y[k])
    targets = [r.pattern(p, c, axes) for c in (x, y)]

    def single(i):
        before, after, w = r.features(i)
        pat = r.pattern(before, after, axes)
        return (
            0.5 * lex[i]
            + 0.3 * r.jac(cur, w)
            + 0.2 * max(r.jac(pat, z) for z in targets)
        )

    old = max(top, key=single) if axes else top[0]
    shared, decision = partition(*(state(previous, sql) for sql in options))
    cues = language(qs[-1], options)
    candidates = set()
    for k, pair in decision.items():
        for v in pair:
            candidates.update(postings[k, v])
    candidates.intersection_update(order[3:])

    def score(i, context):
        pos, neg, common, pair, signals = examples[i]
        if aligned(decision, pos, neg) is None:
            return -1
        overlap = sum(
            pos.get(k) in v and (not neg or set(pair.get(k, ())) == set(v))
            for k, v in decision.items()
        )
        strength = overlap / len(decision) * (1 if neg else 0.5)
        question = r.jac(cur, r.features(i)[2])
        if not context:
            return 0.5 * lex[i] + 0.3 * question + 0.2 * strength
        agreement = sum(common.get(k) == v for k, v in shared.items()) / max(
            len(shared), 1
        )
        return (
            0.35 * lex[i]
            + 0.2 * question
            + 0.2 * agreement
            + 0.1 * r.jac(cues, signals)
            + 0.15 * strength * agreement
        )

    chosen = {}
    for method, context in [("dual", False), ("context", True)]:
        # Legacy fourth retains lexical and contextual credit even without an alignment.
        def value(i):
            value = score(i, context)
            if i != old or value >= 0:
                return value
            common = examples[i][2]
            question = r.jac(cur, r.features(i)[2])
            if not context:
                return 0.5 * lex[i] + 0.3 * question
            agreement = sum(common.get(k) == v for k, v in shared.items()) / max(
                len(shared), 1
            )
            return (
                0.35 * lex[i]
                + 0.2 * question
                + 0.2 * agreement
                + 0.1 * r.jac(cues, examples[i][4])
            )

        chosen[method] = max([old, *sorted(candidates - {old})], key=value)
    return dict(
        old=order[:3] + [old],
        selected=order[:3] + [chosen["context"]],
        dual=chosen["dual"],
        common=shared,
        decision=decision,
        cues=sorted(cues),
        pool=len(candidates),
        rank=order.index(chosen["context"]) + 1,
        dual_rank=order.index(chosen["dual"]) + 1,
    )
