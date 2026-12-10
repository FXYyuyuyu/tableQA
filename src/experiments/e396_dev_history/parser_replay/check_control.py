"""Check whether the recorded response plus current postprocessing reproduces the observed candidate."""
import json
import os
from functools import lru_cache
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parent
HERE = OUT.parent
from mtsql.common import db_path
from mtsql.gen.parser import structured_postprocess
from mtsql.gen.shape_fix import fix
from mtsql.schema.value_index import build_value_map, snap_literals


@lru_cache(maxsize=None)
def current(response, ds, db, shape):
    sql = structured_postprocess(response, db_path(ds, db, testsuite=True))
    sql = snap_literals(sql, build_value_map(db_path(ds, db)))
    return fix(sql) if sql and shape else sql


def main():
    assert os.environ["MTSQL_PARSER_POLICY"] == "fk"
    assert os.environ["MTSQL_VALUE_SNAP_POLICY"] == "scoped"
    data = json.loads((HERE.parent / "e394_budget_audit/audit_report.json").read_text())
    summary = {}
    for ds, n in [("sparc", 422), ("cosql", 293)]:
        runs = data["datasets"][ds]["runs"][:7]
        flags = [yaml.safe_load((HERE.parents[1] / "runs" / r["run"] / "config.yaml").read_text())
                 .get("chain_shape_fix", False) for r in runs]
        total = 0
        diff = []
        for did in range(n):
            record = json.loads((HERE / ds / f"{did}.json").read_text())
            for turn in record["turns"]:
                for slot, chain in enumerate(turn["arms"]["independent"]["chains"]):
                    sql = current(chain["response"], ds, record["db"], flags[slot])
                    total += 1
                    if (sql or "") != (chain["pred_sql"] or ""):
                        diff.append([did, turn["tid"], slot, sql, chain["pred_sql"]])
        summary[ds] = dict(total=total, mismatches=diff)
    (OUT / "control_check.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert all(not d["mismatches"] for d in summary.values()), "See control_check.json"


if __name__ == "__main__":
    main()
