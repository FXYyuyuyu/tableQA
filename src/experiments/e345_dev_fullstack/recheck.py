#!/usr/bin/env python3
"""Sequential final cache-reuse verification; never run two evaluation pools."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    status={'state':'running'}
    path=HERE/'verification_status.json'
    for name,modes in [('e345_dev_fullstack','baseline,signature,candidate,repair_coverage'),
                       ('e348_binary_fullstack','baseline,binary_signature')]:
        out=ROOT/'src/experiments'/name
        archive=out/'before_final_reuse_check';archive.mkdir(exist_ok=True)
        for fn in ['report.json','events.jsonl','run.log']:
            if (out/fn).exists() and not (archive/fn).exists():shutil.copy2(out/fn,archive/fn)
        status.update(experiment=name);path.write_text(json.dumps(status,indent=2))
        env=dict(os.environ,EXPERIMENT_OUT=str(out),EXPERIMENT_MODES=modes,PYTHONPATH='src',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with open(out/'run.log','w') as log:
            subprocess.run([sys.executable,str(HERE/'run.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.loads((out/'report.json').read_text())
        report['verification']=dict(engine_sha256=hashlib.sha256((HERE/'run.py').read_bytes()).hexdigest(),
            dataset_sha256={ds:hashlib.sha256((ROOT/f'data/{ds}/dev.json').read_bytes()).hexdigest() for ds in ['sparc','cosql']},
            prediction_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('pred_*.sql'))},
            reuse_condition='Core SQL, representative SQL, winning members and member column evidence must all match before reusing the deployed e286 output.')
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    status.update(state='complete');path.write_text(json.dumps(status,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        (HERE/'verification_status.json').write_text(json.dumps(dict(state='failed',error=str(exc)),indent=2));raise
