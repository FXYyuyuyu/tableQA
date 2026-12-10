"""Use the same repaired current operation with both prior sources."""
import concurrent.futures,json,sqlite3
import httpx
import checked514 as ch
import run513 as run
from continuation514 import continuation,bind
from nextcheck514 import witnesses
HERE=ch.HERE

def errors(ddl,cols,body):
    conn=sqlite3.connect(':memory:')
    conn.executescript(ddl);conn.execute(f'CREATE TABLE last_result({cols})')
    out=[]
    for rows,want in witnesses(cols):
        conn.execute('DELETE FROM last_result')
        conn.executemany('INSERT INTO last_result VALUES('+','.join('?' for _ in cols.split(','))+')',rows)
        got=ch.run_sql(conn,body)
        if got!=[(want,)]:out.append(dict(last_result=rows,expected=[[want]],actual=got))
    conn.close();return out

def evaluate(folder,strict,records,scoped=False):
    run.HERE=folder;run.execute.cache_clear()
    docs={d['family']:d for d in ch.read(folder/'dialogues.json')}
    views={v['family']:v for v in ch.read(folder/'views.json')}
    strict={x['family']:x for x in strict}
    cache=HERE/'next_repair_cache';cache.mkdir(exist_ok=True)
    def one(r):
        f=r['family'];d=docs[f];db=d['db'];v=views[f]['private'];ck=strict[f]
        cols,_,gold_body=continuation(d['turns'][-1]['q']);bodies=r['bodies']
        assert not errors(d['ddl'],cols,gold_body)
        err=[errors(d['ddl'],cols,b) for b in bodies];ids=[k for k in range(7) if not err[k]]
        cp=r['checked'];cx=r['cross']
        out=dict(family=f,initial_check=cp,initial_cross=cx,checked=cp,cross=cx,checked_cov=r['checked_cov'],cross_cov=r['cross_cov'],private_cov=r['private_cov'],calls=0,valid=len(ids),repair_pass=False)
        if ck['checked_slot'] is None:return out
        if ids:
            w=run.select(db,[bind(bodies[k],cols,v['sqls'][k]) for k in ids])
            if w is None:return out
            body=bodies[ids[w]]
        else:
            k=min(range(7),key=lambda i:(len(err[i]),i))
            prompt=dict(schema=d['ddl'],last_output_relation=f'last_result({cols})',current_request=r['q'],attempt=bodies[k],failed_tests=err[k])
            pl=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role='system',content='Repair this SQLite operation so that it answers the user for arbitrary inputs. The cases are from a separate test database. Use the available relation when requested. Do not hardcode test data. Return one fenced SQL query.'),dict(role='user',content=json.dumps(prompt))])
            if scoped:
                declarations=', '.join(c.strip()+(' TEXT' if c.strip()=='member_name' else ' INTEGER') for c in cols.split(','))
                prompt=dict(ddl=f'CREATE TABLE last_result ({declarations});',current_request=r['q'],
                            checked_io=[dict(input_rows=rows,output_rows=[[want]]) for rows,want in witnesses(cols)])
                pl['messages']=[dict(role='system',content='Write SQLite over the single declared table of previous output rows. It already exists. Return just one fenced sql query answering the request for arbitrary inputs.'),
                                dict(role='user',content=json.dumps(prompt))]
            body=run.query(pl,8017,cache,client)[1]['sql'];out['calls']=1
            if errors(d['ddl'],cols,body):return out
            out.update(repair_pass=True,body=body)
        anchor=v['sqls'][ck['checked_slot']]
        for arm,s in [('checked',anchor),('cross',ck['cross_child']['sql'] if ck['cross']['accepted'] else anchor)]:
            child=bind(body,cols,s)
            if run.execute(db,0,child) is not None:
                out[arm]=run.grade(db,child,r['gold'])
                out[arm+'_cov']=r['private_cov'] or out[arm] or r[arm+'_cov']
        return out
    with httpx.Client(trust_env=False,timeout=150) as client,concurrent.futures.ThreadPoolExecutor(10) as pool:
        return list(pool.map(one,[r for r in records if r['kind']=='dependent' and r['family'] in docs]))
if __name__=='__main__':
    r=ch.read(HERE/'continuation.json');out=[]
    for name,key in [('fresh','explore'),('confirm','confirm')]:
        out.extend(evaluate(HERE/name,ch.read(HERE/f'strict_{key}.json'),r))
    (HERE/'next_repair.json').write_text(json.dumps(out,indent=1))
