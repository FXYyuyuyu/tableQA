#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'))
from mtsql.common import bootstrap_paths
bootstrap_paths()
from mtsql.config import RunConfig
from matched_resources import install,BANK


def main():
    tag,arm=sys.argv[1:3]
    if arm not in ('match','control'):raise ValueError(arm)
    plan=json.loads((HERE/'matched_plan.json').read_text())
    if hashlib.sha256((ROOT/BANK).read_bytes()).hexdigest()!=plan['bank_sha256']:raise RuntimeError('bank changed')
    if arm=='match':install()
    cfg=RunConfig.from_yaml(str(HERE/'cfg'/f'{tag}_{arm}.yaml'))
    from mtsql.pipeline.runner import run
    run(cfg)
    expected=plan['datasets'][cfg.dataset]
    rows=list(map(json.loads,(Path(cfg.run_dir)/'traces.jsonl').read_text().splitlines()))
    keys={(str(x['dialog_id']),int(x['turn_id'])) for x in rows}
    complete=(len(rows)==len(keys)==expected['total'] and keys=={(str(i),0) for i in range(expected['total'])}
              and all(x['n_turns']==1 and x['response'] for x in rows))
    if not complete:
        (Path(cfg.run_dir)/'metrics.json').unlink(missing_ok=True)
        raise RuntimeError('Incomplete first-turn generation; metrics removed')
    (Path(cfg.run_dir)/'e341_complete.json').write_text(json.dumps(dict(complete=True,protocol=plan['protocol'],generated=expected['regenerate'])))


if __name__=='__main__':main()
