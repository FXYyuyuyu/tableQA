"""Read durable generation and scoring progress for each split."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
for split in ("dev","train"):
    for ds in ("sparc","cosql"):
        path=HERE/f"plan_{split}_{ds}.json"
        if not path.exists():
            continue
        plan=json.loads(path.read_text())
        saved=len(list((HERE/split/ds).glob("*.json")))
        print(f"{split} {ds}: {saved}/{len(plan)}")
        report=HERE/f"report_{split}_{ds}.json"
        if report.exists():
            effects=json.loads(report.read_text())["effects"]
            for key in ("pulse-control","shared-control","shared-pulse","shared-archive"):
                e=effects[key]
                print(key,*(f"{metric}={e[metric]}" for metric in ("first","later","qm","im","direct_only_im")))
