"""Only retract an opposing vote when candidates coinciding on the source DB separate on fresh instances."""
from collections import Counter
from contextlib import closing
from functools import lru_cache
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sqlite3
import time

from run487 import HERE,read


@lru_cache(maxsize=2)
def generator(ds):
    path=HERE.parent/'e278_train_testsuite'/'gen.py'
    spec=spec_from_file_location('e487_probe_generator_'+ds,path)
    m=module_from_spec(spec)
    spec.loader.exec_module(m)
    root=HERE.parents[2]/'data'/ds
    m.ORIG=lambda db:str(root/'database'/db/(db+'.sqlite'))
    m.TB={r['db_id']:r for r in read(root/'tables.json')}
    return m


def bag(con,s):
    end=time.monotonic()+0.5
    con.set_progress_handler(lambda:int(time.monotonic()>end),1000)
    try:
        cur=con.execute(s)
        rows=cur.fetchmany(2001)
        if len(rows)>2000 or not cur.description:
            return None
        return len(cur.description),tuple(sorted(tuple(map(repr,r)) for r in rows))
    except sqlite3.Error:
        return None
    finally:
        con.set_progress_handler(None,0)


@lru_cache(maxsize=2048)
def outliers(ds,db,queries,src,k,op):
    G=generator(ds)
    ids=sorted({src,k,*op})
    by_sql={queries[i]:[] for i in ids}
    literals=G.sql_literals(list(by_sql))
    for seed in range(3):
        with closing(G.build(db,literals,f'e487-online-{ds}-{db}-{seed}')) as con:
            for s,seq in by_sql.items():
                b=bag(con,s)
                if b is None:
                    return ()
                seq.append(b)
    votes={i:tuple(by_sql[queries[i]]) for i in ids}
    if votes[src]!=votes[k]:
        return ()
    top=Counter(votes[j] for j in op).most_common()
    if len(top)<2 or top[0][1]<2 or top[0][1]==top[1][1]:
        return ()
    return tuple(j for j in reversed(op) if votes[j]!=top[0][0])[:2]
