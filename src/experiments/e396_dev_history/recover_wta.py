"""Resolve the WTA nested scalar lookup with identical rowid tie ordering."""
from pathlib import Path
import sqlite3,pickle,tempfile
D=Path(__file__).resolve().parent
p=D/'scale/work_cache.pkl'
cache=pickle.loads(p.read_bytes())
for key,entry in list(cache.items()):
    if not entry['error']:continue
    kind,(sql,db)=key
    assert kind=='execute' and db=='wta_1' and any('WHERE last_name = '+name+' LIMIT 1' in sql for name in ('winner_name','loser_name'))
    src=sqlite3.connect(f'file:{D.parents[2]}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True)
    with tempfile.TemporaryDirectory() as tmp:
        con=sqlite3.connect(tmp+'/copy.sqlite')
        src.backup(con)
        # Both original scalar subqueries scan in rowid order. Equality indexes
        # keep matching rows in rowid order, including implicit LIMIT 1 ties.
        for table,col in [('players','last_name'),('rankings','player_id')]:
            con.execute(f'CREATE INDEX recovery_{table} ON {table}({col})')
        plan=list(con.execute('explain query plan '+sql))
        assert any('SCAN matches' in r[-1] for r in plan) and sum('USING INDEX recovery_' in r[-1] or 'USING COVERING INDEX recovery_' in r[-1] for r in plan)==2
        cur=con.execute(sql);cols=tuple(c[0].lower() for c in cur.description)
        rows=[tuple('' if v is None else str(v) for v in r) for r in cur.fetchmany(20000)]
        cache[key]=dict(error=None,value=dict(sig=(tuple(sorted(rows)),len(cols)) if rows else ((),cols),cols=cols,n=len(rows),ncol=len(cols)))
        con.close();src.close()
temp=p.with_suffix('.tmp');temp.write_bytes(pickle.dumps(cache));temp.replace(p)
