"""Score the exported final SQL from scratch and check each table against paired rows."""
from concurrent.futures import ProcessPoolExecutor
import hashlib

from replay import OUT, read, predictions, rows, scoring, write


def evaluate(job):
    ds,sql,gold,db=job
    return job,scoring.label('dev',ds,db,sql,gold)


if __name__=='__main__':
    report=read(OUT/'report.json')
    check={}
    for ds in ('sparc','cosql'):
        records=read(OUT/f'paired_{ds}.json')
        inputs=list(rows('dev',ds))
        exported=predictions(OUT/f'pred_{ds}.sql',inputs)
        jobs={}
        for r,t,sql in zip(records,inputs,exported):
            assert (r['did'],r['tid'],r['db'])==(t['did'],t['tid'],t['db'])
            assert sql==r['arms']['full']['sql']
            for arm in r['arms'].values():
                key=(ds,arm['sql'],t['gold'],t['db'])
                assert jobs.setdefault(key,arm['final'])==arm['final']
        with ProcessPoolExecutor(8) as pool:
            for key,label in pool.map(evaluate,jobs,chunksize=2):
                assert jobs[key]==label,(key,jobs[key],label)
        assert hashlib.sha256((OUT/f'pred_{ds}.sql').read_bytes()).hexdigest()==report[ds]['submission_sha256']
        check[ds]=dict(turns=len(inputs),dialogues=len({r['did'] for r in inputs}),arms=len(records[0]['arms']),
                       independently_scored_unique_sql_gold_database=len(jobs),mismatches=0)
        print(ds,check[ds],flush=True)
    write(OUT/'verification.json',check)
