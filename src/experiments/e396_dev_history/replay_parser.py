"""Legacy parser compatibility on recorded 8B independent model replies."""
import json
from functools import lru_cache
from pathlib import Path
import sys

import yaml
from mtsql.common import db_path
from mtsql.gen.shape_fix import fix
from mtsql.schema.value_index import build_value_map, snap_literals

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e363_parser_integrity"))
import legacy_parser


@lru_cache(maxsize=None)
def extract(response, ds, db, shape_fix):
    sql = legacy_parser.structured_postprocess(response, db_path(ds, db, testsuite=True))
    sql = snap_literals(sql, build_value_map(db_path(ds, db)))
    return fix(sql) if sql and shape_fix else sql


def replay(ds, rows):
    import os
    assert os.environ.get("MTSQL_VALUE_SNAP_POLICY", "scoped") == "scoped"
    runs = json.loads((HERE.parent / "e394_budget_audit/audit_report.json").read_text())
    configs = []
    for run in runs["datasets"][ds]["runs"][:7]:
        config = yaml.safe_load((HERE.parents[1] / "runs" / run["run"] / "config.yaml").read_text())
        assert config["prompt_mode"] == "structured" and config["value_snap"]
        assert not any(config.get(k) for k in ["online_repair", "slot_value", "component_edit"])
        configs.append(config)
    out = []
    previous = None
    for t in rows:
        if t["did"] != previous:
            dialogue = json.loads((HERE / ds / (t["did"] + ".json")).read_text())
            assert dialogue["did"] == t["did"] and dialogue["db"] == t["db"]
            previous = t["did"]
        turn = dialogue["turns"][t["tid"]]
        chains = turn["arms"]["independent"]["chains"]
        assert turn["tid"] == t["tid"] and len(chains) == 7
        assert all(c["question"] == t["q"] and c["source_slot"] == k for k,c in enumerate(chains))
        out.append([extract(c["response"], ds, t["db"], cfg.get("chain_shape_fix", False))
                    for c, cfg in zip(chains, configs)])
    return out
