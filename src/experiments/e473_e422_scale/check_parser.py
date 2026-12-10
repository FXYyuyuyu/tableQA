"""Identify the generation-time parser and value policy behind the frozen e422 sources."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
from functools import lru_cache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'e363_parser_integrity'))
import legacy_parser
from mtsql.common import db_path
from mtsql.gen.parser import structured_postprocess
from mtsql.gen.shape_fix import fix
from mtsql.schema.value_index import build_value_map, _legacy_snap_literals
from mtsql.schema.scoped_values import snap_with_evidence


@lru_cache(maxsize=8192)
def extracts(text, dataset, db):
    valid = db_path(dataset, db, testsuite=True)
    return {'legacy': legacy_parser.structured_postprocess(text, valid),
            'fk': structured_postprocess(text, valid)}


@lru_cache(maxsize=None)
def values(dataset, db):
    return build_value_map(db_path(dataset, db))


def main():
    os.environ['MTSQL_PARSER_POLICY'] = 'fk'
    audit = json.loads((HERE.parent / 'e394_budget_audit/audit_report.json').read_text())
    out = {}
    for ds in ('sparc', 'cosql'):
        out[ds] = {}
        for k, r in enumerate(audit['datasets'][ds]['runs'][:7], 1):
            path = ROOT / 'src/runs' / r['run']
            import yaml
            cfg = yaml.safe_load((path / 'config.yaml').read_text())
            counts = Counter()
            samples = {}
            with (path / 'traces.jsonl').open() as f:
                for tr in map(json.loads, f):
                    counts['turns'] += 1
                    db, sql = tr['db_id'], tr['pred_sql']
                    for parser, raw in extracts(tr['response'], ds, db).items():
                        trial = {'legacy': _legacy_snap_literals(raw, values(ds, db)),
                                 'scoped': snap_with_evidence(raw, db_path(ds, db))[0]}
                        for mode, val in trial.items():
                            if val and cfg.get('chain_shape_fix'):
                                val = fix(val)
                            key = parser + '_' + mode
                            if val != sql:
                                counts[key] += 1
                                samples.setdefault(key, (tr['dialog_id'], tr['turn_id'], sql[:160], val[:160]))
            out[ds]['P'+str(k)] = dict(runs=r['run'], mismatches=counts, examples=samples)
            print(ds, k, dict(counts), flush=True)
    (HERE / 'parser_audit.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    assert not any(r['mismatches']['legacy_legacy'] for ds in out.values() for r in ds.values())


if __name__ == '__main__':
    main()
