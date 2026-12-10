#!/usr/bin/env python3
"""Inspect novel TS coverage under DISTINCT-preserving SQL semantics, evaluation only."""
import glob
import json
import os
import signal
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/experiments/e278_train_testsuite')]
import tsjudge as tj
from eval.exec_eval import postprocess,result_eq


def check(sql,gold,db):
    p,g=postprocess(sql),postprocess(gold)
    files=[str(ROOT/'data/sparc/database'/db/f'{db}.sqlite')]+sorted(glob.glob(str(ROOT/'src/experiments/e278_train_testsuite/suite_train'/db/'*.sqlite')))
    compared=0
    for path in files:
        rp,rg=tj.run(path,p),tj.run(path,g)
        if rg is None:continue
        compared+=1
        if rp is None or not result_eq(rp,rg,'order by' in g.lower()):return dict(equal=False,databases_compared=compared)
    return dict(equal=True,databases_compared=compared)


def main():
    out=[]
    def expired(*_):raise TimeoutError('comparison timeout')
    signal.signal(signal.SIGALRM,expired)
    for ds in ('sparc','cosql'):
        rows=list(map(json.loads,(HERE/f'cases_{ds}.jsonl').read_text().splitlines()))
        seen=set()
        for r in rows:
            key=(r['did'],r['tid'],r['variant'])
            if not r['after'] or r['pool_covered_before'] or key in seen:continue
            seen.add(key)
            signal.alarm(60)
            try:
                old=check(r['old'],r['gold'],r['db'])
                new=check(r['new'],r['gold'],r['db'])
                out.append(dict(dataset=ds,**r,distinct_preserved_before=old,distinct_preserved_after=new))
            except TimeoutError:
                out.append(dict(dataset=ds,**r,error='timeout; unknown, not a wrong label'))
            finally:signal.alarm(0)
    (HERE/'novel_semantics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    for r in out:
        print(r['dataset'],r['did'],r['tid'],r['variant'],r.get('distinct_preserved_before'),r.get('distinct_preserved_after'),r.get('error',''))


if __name__=='__main__':main()
