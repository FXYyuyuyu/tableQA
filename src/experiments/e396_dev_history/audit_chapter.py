"""Reconcile the frozen submissions, full regeneration, and whole-preparation ablation."""
import json
import re
from collections import Counter
from copy import deepcopy
from math import comb
from pathlib import Path

from summarize import counts, difference

HERE = Path(__file__).resolve().parent
REPAIR = HERE.parent / "e393_repair_contribution"
FROZEN = HERE.parent / "e358_select_fullstack"


def read(path):
    return json.loads(path.read_text())


def paired(rows, new, base):
    a, ids = counts(rows, new)
    b, base_ids = counts(rows, base)
    assert ids == base_ids
    switches = Counter(
        int(r["arms"][new]["final"]["ts"]) - int(r["arms"][base]["final"]["ts"])
        for r in rows
    )
    dialogues = Counter(a[:, 3] - b[:, 3])
    return dict(intervals=difference(a, b, [did for did, db in ids]),
                turn_wins_losses=[switches[1], switches[-1]],
                dialogue_wins_losses=[dialogues[1], dialogues[-1]])


def add_repair_control(rows, ds):
    arms = {(r["did"], r["tid"]): r["arms"] for r in rows}
    for arm in arms.values():
        arm["no_repair"] = deepcopy(arm["typed_select"])
    events = [e for e in map(json.loads, (REPAIR / "events.jsonl").read_text().splitlines())
              if e["dataset"] == ds]
    # Both event streams record changes against the same historical baseline.
    for mode, side in [("typed_select", "before"), ("no_repair", "after")]:
        for e in events:
            if e["mode"] == mode:
                arms[e["did"], e["tid"]]["no_repair"]["final"] = e[side]
    for e in read(REPAIR / f"candidate_changes_{ds}.json"):
        arm = arms[e["did"], e["tid"]]["no_repair"]
        assert arm["slots"][e["slot"]] == e["after_labels"]["ts"]
        arm["slots"][e["slot"]] = e["before_labels"]["ts"]
        arm["support"] = sum(arm["slots"])
    a, _ = counts(rows, "no_repair")
    totals = a.sum(axis=0)
    official = read(REPAIR / "report.json")["datasets"][ds]["no_repair"]["metrics"]
    for i, metric in [(2, "QM-TS"), (3, "IM-TS")]:
        assert abs(100 * totals[i] / totals[i+2] - official[metric]) < 1e-8


def trace_drift(ds, rows):
    runs = read(HERE.parent / "e394_budget_audit/audit_report.json")["datasets"][ds]["runs"][:7]
    archive = []
    for run in runs:
        path = HERE.parents[1] / "runs" / run["run"] / "traces.jsonl"
        with path.open() as records:
            archive.append({(str(r["dialog_id"]), r["turn_id"]): (r["response"], r["pred_sql"] or "")
                            for r in map(json.loads, records)})
    changes = Counter()
    for did in dict.fromkeys(r["did"] for r in rows):
        dialogue = read(HERE / ds / f"{did}.json")
        for turn in dialogue["turns"]:
            key = (did, turn["tid"])
            changes_this_turn = 0
            for k, chain in enumerate(turn["arms"]["independent"]["chains"]):
                response, sql = archive[k][key]
                if sql != (chain["pred_sql"] or ""):
                    changes_this_turn += 1
                    changes["changed_sql_slots"] += 1
                    changes["changed_sql_same_response"] += int(response == chain["response"])
            changes["changed_sql_turns"] += int(changes_this_turn > 0)
    def predictions(mode):
        # Each interaction is separated by an empty line, one SQL per question.
        data = (HERE / "history" / f"pred_{ds}_{mode}.sql").read_text().strip().split("\n\n")
        queries = [sql for block in data for sql in block.splitlines()]
        assert len(queries) == len(rows)
        return queries
    for row, old, new in zip(rows, predictions("typed_select"), predictions("independent")):
        if row["arms"]["typed_select"]["final"]["ts"] and not row["arms"]["independent"]["final"]["ts"]:
            old_star = re.match(r"^select\s+(?:distinct\s+)?\*\s+from\b", old, re.I)
            new_qualified = re.match(r"^select\s+(?:distinct\s+)?\w+\.\*\s+from\b", new, re.I)
            changes["loss_with_qualified_star"] += int(bool(old_star and new_qualified))
            changes["loss_with_new_left_join"] += int("left join" in new.lower() and "left join" not in old.lower())
    return changes


def audit(ds, turns, dialogues):
    path = f"paired_{ds}.json"
    rows = read(HERE / "sampling" / path)
    history = read(HERE / "history" / path)
    scale = read(HERE / "scale" / path)
    assert len(rows) == len(history) == len(scale) == turns
    assert len(set(r["did"] for r in rows)) == dialogues
    assert len(set((r["did"], r["tid"]) for r in rows)) == turns
    pred = f"pred_{ds}_typed_select.sql"
    assert all((root / pred).read_bytes() == (FROZEN / pred).read_bytes()
               for root in [REPAIR, HERE/"history", HERE/"sampling", HERE/"scale"])
    for r, h, s in zip(rows, history, scale):
        for key in ["did", "tid", "db"]:
            assert r[key] == h[key] == s[key]
        arms = r["arms"]
        assert arms["typed_select"] == h["arms"]["typed_select"] == s["arms"]["typed_select"]
        assert h["arms"]["independent"] == s["arms"]["q8b"]
        arms.update(h["arms"])
    add_repair_control(rows, ds)
    comparisons = [("typed_select", "sc7"), ("typed_select", "no_repair"),
        ("shared_all", "independent"), ("independent", "typed_select"), ("independent", "sc7")]
    subsets = {}
    for mode in ["typed_select", "sc7"]:
        # A k-subset misses every correct candidate in C(7-support,k) cases.
        subsets[mode] = [100 * sum(1-comb(7-r["arms"][mode]["support"], k)/comb(7, k)
                            for r in rows) / turns for k in range(1, 8)]
    transitions = Counter()
    for r in rows:
        old, new = (r["arms"][m] for m in ["typed_select", "independent"])
        if old["final"]["ts"] != new["final"]["ts"]:
            direction = "gain" if new["final"]["ts"] else "loss"
            failed = old if direction == "gain" else new
            cause = "covered" if failed["support"] else "uncovered"
            transitions[direction+"_"+cause] += 1
    return dict(paired={f"{a}-{b}": paired(rows, a, b) for a,b in comparisons},
                trace_drift=trace_drift(ds, rows), mean_subset_coverage=subsets, changed_final_by_losing_pool=transitions)


if __name__ == "__main__":
    results = {ds: audit(ds, n, d) for ds, n, d in [("sparc", 1203, 422), ("cosql", 1007, 293)]}
    print(json.dumps(results, indent=2))
