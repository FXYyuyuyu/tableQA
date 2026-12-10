"""Pair compatibility output with the same 8B rollout and the archived submissions."""
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from audit_chapter import FROZEN, paired, read

report = {}
for ds, turns, dialogues in [("sparc", 1203, 422), ("cosql", 1007, 293)]:
    rows = read(OUT / f"paired_{ds}.json")
    baseline = read(OUT.parent / "history" / f"paired_{ds}.json")
    assert len(rows) == len(baseline) == turns
    assert len(set(r["did"] for r in rows)) == dialogues
    assert len(set((r["did"], r["tid"]) for r in rows)) == turns
    losses = recovered = 0
    for new, old in zip(rows, baseline):
        assert all(new[k] == old[k] for k in ["did", "tid", "db"])
        assert new["arms"]["typed_select"] == old["arms"]["typed_select"]
        new["arms"]["independent"] = old["arms"]["independent"]
        if old["arms"]["typed_select"]["final"]["ts"] and not old["arms"]["independent"]["final"]["ts"]:
            losses += 1
            recovered += int(new["arms"]["compatibility"]["final"]["ts"])
    fn = f"pred_{ds}_typed_select.sql"
    assert (FROZEN / fn).read_bytes() == (OUT / fn).read_bytes()
    report[ds] = {base: paired(rows, "compatibility", base)
                  for base in ["independent", "typed_select"]}
    report[ds]["frozen_correct_lost_in_regeneration"] = losses
    report[ds]["of_these_recovered_by_compatibility"] = recovered
    report[ds]["metrics"] = read(OUT / "report.json")["datasets"][ds]["compatibility"]["metrics"]
(OUT / "paired_report.json").write_text(json.dumps(report, indent=2) + "\n")
