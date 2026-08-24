"""Online candidate selectors for the predicted-history harness.

Each selector is a pure function `(cands, ctx) -> selected_index`. `cands` is the list of
candidate dicts produced for ONE turn: {sql, source, correct, db_id, utterance, ...}.
`ctx` carries run-level state (source weights, per-source vote cap, prev_state).

The SAME functions are used by:
  - scripts/selector_eval.py  (ONLINE: the pick is carried as predicted history and re-generation
    happens under each selector's own history -> real end-to-end test-suite metrics)
  - scripts/selector_eval.py --replay_only  (DIAGNOSTIC: score selectors on a FROZEN pool; upper
    bound only, never reported as online)

`correct` is used ONLY for retrospective scoring/calibration, NEVER as a selection signal here.
"""
import re
from collections import Counter, defaultdict

from t2sql import executor

_WS = re.compile(r"\s+")
_AGG = re.compile(r"\b(count|sum|avg|min|max)\s*\(", re.I)


def base_source(src):
    """Strip decoration suffixes ('+snap', '+fix') to the underlying model name."""
    return str(src or "?").split("+")[0]


# --------------------------------------------------------------------------- #
# signatures / clustering
# --------------------------------------------------------------------------- #
def norm_sql(sql):
    if not sql:
        return ""
    s = sql.strip().rstrip(";").replace('"', "'").replace("`", "")
    return _WS.sub(" ", s).strip().lower()


def _select_clause(low):
    m = re.search(r"\bselect\b(.*?)\bfrom\b", low, re.S)
    return m.group(1).strip() if m else ""


def struct_sig(sql):
    """Schema-free structural skeleton: clause set / star / distinct / aggs / #proj items."""
    low = norm_sql(sql)
    if not low:
        return "EMPTY"
    clauses = [c for c in ("select", "from", "where", "group by", "having",
                           "order by", "limit", "union", "intersect", "except")
               if re.search(r"\b" + re.escape(c) + r"\b", low)]
    sel = _select_clause(low)
    depth, items = 0, (1 if sel else 0)
    for ch in sel:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            items += 1
    return "|".join(["cl=" + ",".join(clauses), "star=" + str(int("*" in sel)),
                     "dist=" + str(int(sel.startswith("distinct"))),
                     "agg=" + ",".join(sorted(set(m.lower() for m in _AGG.findall(low)))),
                     "nproj=" + str(items)])


def _clusters(cands, keyfn):
    groups = defaultdict(list)
    for i, c in enumerate(cands):
        groups[keyfn(c)].append(i)
    return groups


def _pick_from(idxs):
    """Representative index of a cluster: lowest generation index (stable, favours temp-0 argmax)."""
    return min(idxs)


# --------------------------------------------------------------------------- #
# selectors  (return index into cands)
# --------------------------------------------------------------------------- #
def current_first_sample(cands, ctx=None):
    """Baseline: the first candidate in generation order == CoE greedy (temp-0 argmax)."""
    return 0


def _denotation_key(ex):
    """Column-permutation-invariant denotation key. None for execution ERRORS (always wrong);
    empty results DO cluster (a query can legitimately return 0 rows). Matches ranking.denotation_key
    but depends only on the executor (no sqlglot), so selection stays import-light."""
    if ex.status != "ok":
        return None
    order = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in order) for r in ex.rows)


def majority_denotation(cands, ctx=None):
    """MBR-Exec / self-consistency: largest execution-denotation cluster (column-order robust).
    Errors are dispreferred; ties break to the lowest generation index."""
    keys = [_denotation_key(executor.run(c["sql"], c["db_id"])) for c in cands]
    cnt = Counter(k for k in keys if k is not None)
    energy = [1.0 if keys[i] is None else -cnt[keys[i]] for i in range(len(cands))]
    return min(range(len(cands)), key=lambda i: (energy[i], i))


def majority_norm_sql(cands, ctx=None):
    groups = _clusters(cands, lambda c: norm_sql(c["sql"]))
    best = max(groups.values(), key=lambda g: (len(g), -min(g)))
    return _pick_from(best)


def majority_struct(cands, ctx=None):
    groups = _clusters(cands, lambda c: struct_sig(c["sql"]))
    best = max(groups.values(), key=lambda g: (len(g), -min(g)))
    return _pick_from(best)


def source_capped_major(cands, ctx=None):
    """Normalised-SQL majority where each source contributes at most `cap` votes to a cluster --
    neutralises one source flooding the pool with identical strings (pollution)."""
    cap = (ctx or {}).get("cap", 2)
    groups = _clusters(cands, lambda c: norm_sql(c["sql"]))
    best, best_score = None, None
    for idxs in groups.values():
        per_src = Counter(base_source(cands[i]["source"]) for i in idxs)
        score = sum(min(cap, n) for n in per_src.values())
        key = (score, -min(idxs))
        if best_score is None or key > best_score:
            best, best_score = idxs, key
    return _pick_from(best)


def source_weighted_major(cands, ctx=None):
    """Normalised-SQL majority where each vote is weighted by its source's calibrated reliability."""
    w = (ctx or {}).get("source_weight", {})
    default = (ctx or {}).get("default_weight", 0.5)
    groups = _clusters(cands, lambda c: norm_sql(c["sql"]))
    best, best_score = None, None
    for idxs in groups.values():
        score = sum(w.get(base_source(cands[i]["source"]), default) for i in idxs)
        key = (score, -min(idxs))
        if best_score is None or key > best_score:
            best, best_score = idxs, key
    return _pick_from(best)


# value_literal_fix is a POST-selection repair applied to the chosen SQL, not a different pick.
# Selector #6 reuses source_weighted_major for the pick; the fix is applied by the harness via
# `POST_FIX[name]`. See t2sql.valuefix.value_literal_fix.
SELECTORS = {
    "current_first_sample":  current_first_sample,
    "majority_denotation":   majority_denotation,
    "majority_norm_sql":     majority_norm_sql,
    "majority_struct":       majority_struct,
    "source_capped_major":   source_capped_major,
    "source_weighted_major": source_weighted_major,
    "source_weighted_major__valuefix": source_weighted_major,
}

# selectors that additionally apply value_literal_fix to the selected SQL
APPLY_VALUEFIX = {"source_weighted_major__valuefix"}


def compute_source_weights(dialogs):
    """Source reliability = per-source EX-correct rate over a CALIBRATION split.

    `dialogs` : iterable of turn-candidate lists [[cand, ...], ...] OR a trellis-style dict.
    Uses the gold-derived `correct` flag -- PERMITTED for calibration only (never at inference).
    Returns {'overall': {src: acc}, 'by_pattern': {(src, pat): acc}}.
    """
    tot, ok = Counter(), Counter()
    ptot, pok = Counter(), Counter()
    for turn_cands in dialogs:
        for c in turn_cands:
            s = base_source(c["source"])
            tot[s] += 1
            ok[s] += int(bool(c.get("correct")))
            pat = c.get("_pattern", "*")
            ptot[(s, pat)] += 1
            pok[(s, pat)] += int(bool(c.get("correct")))
    overall = {s: ok[s] / tot[s] for s in tot}
    by_pattern = {f"{s}|{p}": pok[(s, p)] / ptot[(s, p)] for (s, p) in ptot}
    return {"overall": overall, "by_pattern": by_pattern,
            "_counts": {s: tot[s] for s in tot}}
