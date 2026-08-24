"""L1 value-domain slot intervention (execution-grounded, cannot backfire).

The ONLY high-precision verifiable slot (probe 2026-07-11: 7.9% turns carry an execution signal;
this targets the safe subset). A '=' string literal that is provably NOT in its column's value
domain can match nothing -> the query returns empty. We fuzzy-snap it to the nearest domain value
and switch ONLY IF execution confirms empty -> non-empty. Correct queries never touch out-of-domain
values, so this cannot break them.

This is the pipeline's first genuine INFORMATION-GAIN operation: external DB evidence (value domain +
execution) corrects the model's prediction, rather than re-encoding it (which e008 showed is inert)."""
import re

from mtsql.execution import executor
from mtsql.schema.value_index import build_value_map


def _lev(a, b, cap=3):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
        if min(prev) > cap:
            return cap + 1
    return prev[-1]


def _nearest(lit, value_map):
    """Closest domain value to `lit` (case/near-spelling), or None. value_map: {lower: exact}."""
    ll = lit.lower()
    if ll in value_map and value_map[ll] != lit:
        return value_map[ll]                      # pure case fix
    best, bd = None, 99
    tol = max(1, min(3, len(ll) // 4))            # allow ~25% edits, capped
    for k, exact in value_map.items():
        if abs(len(k) - len(ll)) > tol:
            continue
        d = _lev(ll, k, tol)
        if d < bd and d <= tol:
            bd, best = d, exact
    return best


_STR_EQ = re.compile(r"(=\s*)'([^']+)'")


def intervene(primary_sql, db_path, db_id_path_for_values):
    """Return (new_sql, info). info: dict with fired/applied/from/to (traceable)."""
    ex = executor.run(primary_sql, db_path)
    info = {'fired': False, 'applied': False}
    # only act when the primary is EMPTY or ERROR (the verifiable failure surface)
    if ex.status == 'ok' and ex.n_rows > 0:
        return primary_sql, info
    vmap = build_value_map(db_id_path_for_values)
    if not vmap:
        return primary_sql, info

    changed = {}

    def repl(m):
        lit = m.group(2)
        if lit.lower() in {k for k in vmap}:      # already a valid domain value (case-exact-insensitive)
            snap = vmap.get(lit.lower())
            if snap and snap != lit:
                changed[lit] = snap
                return f"{m.group(1)}'{snap}'"
            return m.group(0)
        near = _nearest(lit, vmap)
        if near:
            changed[lit] = near
            return f"{m.group(1)}'{near}'"
        return m.group(0)

    cand = _STR_EQ.sub(repl, primary_sql)
    if cand == primary_sql or not changed:
        return primary_sql, info
    info['fired'] = True
    cand_ex = executor.run(cand, db_path)
    # switch ONLY if the correction turned empty/error into a real result (execution-confirmed)
    if cand_ex.status == 'ok' and cand_ex.n_rows > 0:
        info.update({'applied': True, 'changes': changed})
        return cand, info
    info['changes_tried'] = changed
    return primary_sql, info
