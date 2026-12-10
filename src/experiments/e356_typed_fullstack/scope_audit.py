#!/usr/bin/env python3
"""Official candidate-level labels for every proven dev repair, not just selected SQL."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(ROOT/'src/experiments/e345_dev_fullstack'),
             str(ROOT/'src/experiments/e149_oracle_anatomy'),str(ROOT/'src/experiments/e278_train_testsuite')]
import run as engine


def main():
    engine.init_worker()
    proofs=list(map(json.loads,(HERE/'proof_cases.jsonl').read_text().splitlines()))
    rows={ds:json.loads((ROOT/f'src/experiments/e273_select_train/cache_dev_e335ng_{tag}.json').read_text()) for ds,tag in [('sparc','s'),('cosql','c')]}
    cache={};out=[];counts=Counter()
    for p in proofs:
        ds=p['dataset'];t=rows[ds][p['index']];gold=' '.join(t['gold'].strip('\t ;').split())
        labels={}
        for kind in ['before','after']:
            job=('label',(ds,p[kind],gold,p['db']))
            if job not in cache:
                _,r=engine.pool_job(job)
                if r['error']:raise RuntimeError(r['error'])
                cache[job]=r['value']
            labels[kind]=cache[job]
        if p['layer']=='core':
            counts['core_candidates']+=1
            counts['original_ts_wrong']+=not labels['before']['ts']
            counts['fixed_ts']+=labels['after']['ts'] and not labels['before']['ts']
            counts['broken_ts']+=labels['before']['ts'] and not labels['after']['ts']
        out.append(dict(**p,labels=labels,evaluation_only=True))
    (HERE/'scope_audit.json').write_text(json.dumps(dict(counts=dict(counts),cases=out),ensure_ascii=False,indent=2))
    print(dict(counts),flush=True)


if __name__=='__main__':main()
