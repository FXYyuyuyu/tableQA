"""Counterfactual last-result substitution applied to the frozen turn-eight bodies."""
import json,re,sqlite3
import checked514 as ch
import run513 as run
from continuation514 import bind,continuation
HERE=ch.HERE

def witnesses(cols):
    if cols=='member_name, total':
        return [([('A',3),('B',8)],8),([('B',4)],4)]
    if cols=='member_name':
        return [([('A',),('B',)],2),([],0)]
    if cols=='n':
        return [([(3,)],4),([(0,)],1)]
    if cols=='member_id, n':
        return [([(2,0),(4,1)],1), ([(2,1)],0)]
    raise ValueError(cols)

def check(ddl,cols,bodies):
    with sqlite3.connect(':memory:') as conn:
        conn.executescript(ddl)
        conn.execute(f'CREATE TABLE last_result({cols})')
        passed=[True]*len(bodies)
        for rows,expected in witnesses(cols):
            conn.execute('DELETE FROM last_result')
            conn.executemany('INSERT INTO last_result VALUES('+','.join('?' for _ in cols.split(','))+')',rows)
            passed=[ok and ch.run_sql(conn,s)==[(expected,)] for ok,s in zip(passed,bodies)]
    return [i for i,ok in enumerate(passed) if ok]

def main():
    records=ch.read(HERE/'continuation.json');out=[]
    for folder,key in [('fresh','explore'),('confirm','confirm')]:
        run.HERE=HERE/folder;run.execute.cache_clear()
        docs={d['family']:d for d in ch.read(run.HERE/'dialogues.json')}
        views={r['family']:r for r in ch.read(run.HERE/'views.json')}
        strict={r['family']:r for r in ch.read(HERE/f'strict_{key}.json')}
        for r in records:
            f=r['family']
            if f not in docs or r['kind']!='dependent':continue
            d=docs[f];db=d['db'];bodies=r['bodies'];cols,_,gold_body=continuation(d['turns'][-1]['q'])
            assert check(d['ddl'],cols,[gold_body])==[0]
            ids=check(d['ddl'],cols,bodies)
            orig=views[f]['private']['sqls'];sc=strict[f]
            private=[bind(b,cols,a) for b,a in zip(bodies,orig)]
            i=run.select(db,[private[k] for k in ids]) if ids else None
            row=dict(family=f,eligible=len(ids),checked=r['checked'],cross=r['cross'],pool_private=r['private_cov'])
            if i is not None and sc['checked_slot'] is not None:
                k=ids[i];anchor=orig[sc['checked_slot']]
                for label,sql in [('checked',anchor),('cross',sc['cross_child']['sql'] if sc['cross']['accepted'] else anchor)]:
                    cand=bind(bodies[k],cols,sql)
                    if run.execute(db,0,cand) is not None:
                        row[label]=run.grade(db,cand,r['gold'])
            out.append(row)
    (HERE/'nextcheck.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
