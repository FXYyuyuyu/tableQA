"""Generate a distinguishing example from schema and current SQL candidates."""
import importlib.util
import sqlite3
import time
from collections import Counter
from contextlib import closing
from functools import lru_cache
from hashlib import sha256

from e477_common import EXPS


@lru_cache(maxsize=1)
def generator():
    spec=importlib.util.spec_from_file_location('e477_inference_fixture',EXPS/'e278_train_testsuite'/'gen.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=512)
def distinguish(db,a,b):
    gen=generator()
    lits=gen.sql_literals([a,b])
    seed=sha256((a+'\n'+b).encode()).hexdigest()[:16]
    for n in range(2):
        try:
            with closing(gen.build(db,lits,f'e477:{seed}:{n}')) as con:
                con.execute('PRAGMA query_only=ON')
                deadline=time.monotonic()+0.4
                con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
                observations=[]
                bags=[]
                for sql in (a,b):
                    cur=con.execute(sql)
                    batch=cur.fetchmany(1001)
                    if len(batch)>1000 or not cur.description:
                        break
                    bags.append((len(cur.description),Counter(tuple(map(repr,r)) for r in batch)))
                    observations.append(dict(columns=[c[0] for c in cur.description],
                                             rows=len(batch),example=[[str(x)[:64] for x in r] for r in batch[:3]]))
                if len(bags)==2 and bags[0]!=bags[1]:
                    return observations
        except (sqlite3.Error,KeyError,ValueError,OverflowError):
            continue
    return None
