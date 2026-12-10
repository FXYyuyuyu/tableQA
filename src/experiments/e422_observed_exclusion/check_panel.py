"""Verify exported SQL, new-panel labels and warm CPU cost of the added check."""
from collections import Counter
from statistics import median
import time
import numpy as np
from replay import OUT, EXPS, ROOT, rows, read, write, replay
from guard import stream
from submit import submit as propose


def full_panel(ds):
    fresh=read(OUT/'new_panel'/f'paired_{ds}.json')
    old=[]
    state={}
    for r in fresh:
        d=r['did']
        sql,sig=propose(r['q'],r['sql'],state.get(d))
        state[d]=sig
        if sig:assert r['changed'] and sql==r['submitted']
        old.append(dict(did=d,tid=r['tid'],db=r['db'],sql=sql,changed=bool(sig),
                        after=r['after'] if sig else r['labels']))
    return replay(ds,fresh,old)


if __name__=='__main__':
    report={}
    for ds in ('sparc','cosql'):
        result, cases=full_panel(ds)
        write(OUT/'new_panel'/f'guarded_{ds}.json',cases)
        ds_rows=[dict(r,dataset=ds) for r in rows('dev',ds)]
        expected=read(OUT/f'paired_dev_{ds}.json')
        totals=[]
        checked=[]
        for trial in range(4):
            start=time.perf_counter()
            iterator=stream(ds_rows,ROOT/'data')
            samples=[]
            for row in expected:
                before=time.perf_counter()
                got=next(iterator)
                elapsed=time.perf_counter()-before
                assert (got['did'],got['tid'],got['sql'],got['reason'])==(row['did'],row['tid'],row['sql'],row['reason'])
                if got['reason']!='ineligible':
                    samples.append(elapsed)
            assert next(iterator,None) is None
            if trial:
                totals.append(time.perf_counter()-start)
                checked.extend(samples)
        report[ds]=dict(new_panel=result,rounds=len(expected),
                        checks_per_pass=len(checked)//3,median_full_pass_seconds=median(totals),
                        checked_median_ms=1000*median(checked),checked_p95_ms=1000*np.percentile(checked,95))
    write(OUT/'confirmation_and_cost.json',report)
