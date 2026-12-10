from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import time
OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e418_exclusion'))
from run import read,write,ROOT,rows
from exclusion_sql import parse_exclusion
from sqlglot import exp


def evaluate(task):
    ds,row,submitted=task
    root,parts,anchor,sub=parse_exclusion(row['sql'])
    # NOT (IN IS TRUE) retains both FALSE and UNKNOWN.
    clauses=[p.copy() for p in parts if p is not anchor]
    clauses.append(exp.Not(this=exp.Paren(this=exp.Is(this=anchor.this.copy(),expression=exp.true()))))
    retained=root.copy()
    retained.set('where', exp.Where(this=exp.and_(*clauses)))
    db=row['db']
    original=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    suite=sorted((ROOT/'data/sparc/database-testsuite'/db).glob('*.sqlite'))
    assert suite
    stmt=('WITH base_ans AS ('+root.sql(dialect='sqlite')+'), '
          'd AS (SELECT DISTINCT * FROM base_ans), '
          'u AS (SELECT DISTINCT * FROM ('+retained.sql(dialect='sqlite')+')), '
          'v AS ('+submitted['sql']+') '
          'SELECT (SELECT count(*) FROM base_ans)-(SELECT count(*) FROM d),'
          '(SELECT count(*) FROM (SELECT * FROM u EXCEPT SELECT * FROM d)),'
          '(SELECT count(*) FROM (SELECT * FROM u EXCEPT SELECT * FROM v)),'
          '(SELECT count(*) FROM (SELECT * FROM d EXCEPT SELECT * FROM u)),'
          '(SELECT count(*) FROM (SELECT * FROM v EXCEPT SELECT * FROM u))')
    events=[]
    for source,path in [('original',original)]+[('suite',p) for p in suite]:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
            deadline=time.monotonic()+30
            conn.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
            duplicate,unknown,collision,check_a,check_b=conn.execute(stmt).fetchone()
            assert not check_a and not check_b,(ds,db,path.name)
            events.append(dict(source=source,instance=path.name,duplicate=duplicate,unknown=unknown,collision=collision))
    return dict(did=row['did'],tid=row['tid'],db=db,before=row['labels'],after=submitted['after'],instances=events)


if __name__=='__main__':
    summary={}
    for ds in ('sparc','cosql'):
        old=list(rows('dev',ds)); new=read(EXPS/'e421_exclusion_history'/f'paired_dev_{ds}_carry.json')
        assert [(r['did'],r['tid']) for r in old]==[(r['did'],r['tid']) for r in new]
        tasks=[(ds,r,t) for r,t in zip(old,new) if t['changed']]
        with ProcessPoolExecutor(6) as pool: events=list(pool.map(evaluate,tasks))
        write(OUT/f'cases_{ds}.json',events)
        info={}
        for source in ['original','suite']:
            count=Counter();flipped=Counter()
            for ev in events:
                tests=[r for r in ev['instances'] if r['source']==source]
                reasons=[k for k in ('duplicate','unknown','collision') if any(r[k] for r in tests)]
                category='+'.join(reasons) or 'none'
                count[category]+=1
                if ev['before']['ts']!=ev['after']['ts']:
                    flipped[category+(' win' if ev['after']['ts'] else ' loss')]+=1
            info[source]=dict(triggers=count,ts_flips=flipped)
        summary[ds]=info
    write(OUT/'report.json',summary)
    print(summary)
