"""Exact frozen-result comparison with bounded materialization and row-count witnesses."""
import itertools,sqlite3,time
from collections import Counter
from pathlib import Path
from eval.exec_eval import result_eq

def compare_pair(path,pred,gold,order_matters,memory_rows=200000):
    """None means invalid gold (frozen train-suite skip); computational unknown raises.

    For a small gold result, len(gold)+1 candidate rows suffice for an exact
    cardinality rejection. For large results with at most six columns, streamed multisets (or
    ordered streams) enumerate the same joint column permutations as the official comparison.
    """
    path=Path(path)
    if not path.exists():raise FileNotFoundError(path)
    con=sqlite3.connect(f'file:{path}?mode=ro',uri=True);con.text_factory=lambda b:b.decode(errors='ignore')
    start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>30),10000)
    def cursor(sql):
        try:return con.execute(sql)
        except sqlite3.Warning as exc:
            if "one statement at a time" in str(exc):return None
            raise
        except sqlite3.Error as exc:
            message=str(exc).lower()
            if 'interrupt' in message:raise TimeoutError('comparison SQL30s budget') from exc
            if any(x in message for x in ['locked','busy','memory','disk i/o','malformed','unable to open']):raise RuntimeError('SQLite resource/data failure: '+str(exc)) from exc
            return None
    def rows(cur):
        while True:
            batch=cur.fetchmany(4096)
            if not batch:break
            yield from batch
    try:
        gcur=cursor(gold)
        if gcur is None:return None
        g=gcur.fetchmany(memory_rows+1)
        if len(g)<=memory_rows:
            pcur=cursor(pred)
            if pcur is None:return False
            p=pcur.fetchmany(len(g)+1)
            return bool(result_eq(p,g,order_matters))
        pcur=cursor(pred)
        if pcur is None:return False
        if len(pcur.description)!=len(gcur.description):return False
        columns=len(gcur.description)
        if columns<=6:
            gstream=itertools.chain(g,rows(gcur));pstream=rows(pcur)
            if order_matters:
                sentinel=object();perms=list(itertools.permutations(range(columns)))
                for grow,prow in itertools.zip_longest(gstream,pstream,fillvalue=sentinel):
                    if grow is sentinel or prow is sentinel:return False
                    perms=[perm for perm in perms if grow==tuple(prow[j] for j in perm)]
                    if not perms:return False
                return True
            gc=Counter(gstream)
            if columns==1:
                for row in pstream:
                    gc[row]-=1
                    if gc[row]<0:return False
                return all(n==0 for n in gc.values())
            pc=Counter();total=sum(gc.values());seen=0
            for row in pstream:
                pc[row]+=1;seen+=1
                if seen>total:return False
            if seen!=total:return False
            gold_sets=[{row[i] for row in gc} for i in range(columns)]
            pred_sets=[{row[i] for row in pc} for i in range(columns)]
            for perm in itertools.permutations(range(columns)):
                if any(gold_sets[i]!=pred_sets[j] for i,j in enumerate(perm)):continue
                transformed=Counter({tuple(row[j] for j in perm):n for row,n in pc.items()})
                if gc==transformed:return True
            return False
        # A count inequality is also exact for wide results. Equal huge wide
        # results remain unknown, rather than being silently truncated/scored.
        def count(sql):
            cur=cursor('SELECT COUNT(*) FROM (\n'+sql.strip().rstrip(';')+'\n) AS result_rows')
            return None if cur is None else cur.fetchone()[0]
        ng=count(gold);np=count(pred)
        if ng is not None and np is not None and ng!=np:return False
        raise MemoryError('wide equal-size result exceeds comparison materialization budget')
    except sqlite3.Error as exc:
        if 'interrupt' in str(exc).lower():raise TimeoutError('comparison SQL30s budget') from exc
        raise
    finally:con.close()
