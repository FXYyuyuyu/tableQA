"""Prospective scalar transformations and a typed-relation control."""
import concurrent.futures,json,sqlite3
import httpx
import run515 as e
import scalar515 as scal
from continuation514 import bind as bind_output
from entity515 import UNSEEN
from feedback514 import solve

def numeric_table(d,q,k,arm,client):
    ctx=dict(schema=d['ddl'],history_questions=[t['q'] for t in d['turns']],current_request=q)
    system=e.run.MODES[k]+' Write one SQLite query. '
    if arm=='relation':
        ctx['last_output_relation']='last_result(n) represents the result displayed for the preceding user question.'
        system+='You may use the available output relation. '
    else:
        ctx['prior_output']=dict(shape='one numeric answer',origin='numeric value displayed for the previous request',
                                 relation='last_result(n INTEGER)',read_scalar='(SELECT n FROM last_result)')
        system+='The numeric value is stored in column n of a one-row SQLite relation. '
    pl=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),
            messages=[dict(role='system',content=system+'Return one fenced sql query.'),dict(role='user',content=json.dumps(ctx))])
    return e.sql_text(e.model(pl,k,client)['text'] or '')
def run():
    results=[]
    with httpx.Client(timeout=150,trust_env=False) as client:
        for label,folder,suffix in [('first',e.PREV/'fresh','explore'),('second',e.PREV/'confirm','confirm'),('third',e.PREV/'prospective','prospective'),('unseen',e.HERE/'unseen','unseen')]:
            e.run.HERE=folder;e.run.execute.cache_clear();docs={d['family']:d for d in e.chk.read(folder/'dialogues.json')}
            if label=='unseen':
                initial=e.chk.read(e.HERE/'entity_unseen.json');v=[];sources={}
                for r in initial:
                    f=r['family'];d=docs[f];db=d['db'];ls=[r['variants']['bare'][str(k)] for k in range(7)]
                    ss=[z['sql'] for z in ls];flags=[e.run.grade(db,s,d['turns'][-1]['gold']) for s in ss]
                    w=e.run.select(db,ss);sources[f]=ss
                    v.append(dict(family=f,condition='far',body=[z['body'] for z in ls],private=dict(sqls=ss,flags=flags,y=w is not None and flags[w],chosen=w)))
                prior={z['family']:z for z in solve(v,folder,UNSEEN,allow_feedback=False)}
                qset=[('twice','What is twice that last reported count?','n*2',lambda n:n*2),
                      ('difference','Subtract that last reported count from twenty. What is the difference?','20-n',lambda n:20-n),
                      ('even','Is that last count even? Give 1 for yes and 0 for no.','n%2=0',lambda n:int(n%2==0))]
            else:
                prior={z['family']:z for z in e.chk.read(e.PREV/f'strict_{suffix}.json')}
                sources={z['family']:z['private']['sqls'] for z in e.chk.read(folder/'views.json')}
                prev=e.chk.read((folder if label=='third' else e.PREV)/'continuation.json')
            tasks=[]
            for f,d in docs.items():
                if 'how many members' not in d['turns'][-1]['q'].lower():continue
                c=prior[f]
                if c['checked_slot'] is None:continue
                anchor=c['cross_child']['sql'] if c['cross']['accepted'] else sources[f][c['checked_slot']]
                obs=e.run.execute(d['db'],0,anchor)
                if obs is None or obs[0]!=1 or len(obs[1])!=1 or type(obs[1][0][0])!=int:continue
                sets=qset if label=='unseen' else [('old',next(x['q'] for x in prev if x['family']==f and x['kind']=='dependent'),'n+1',lambda n:n+1)]
                for tag,q,expr,fn in sets:
                    gold=bind_output(f'SELECT {expr} FROM last_result','n',d['turns'][-1]['gold'])
                    arms=['relation','typed_table','number','number_value'] if label=='unseen' else ['typed_table']
                    for arm in arms:
                        tasks.append((d,f,anchor,obs[1][0][0],tag,q,fn,gold,arm))
            def evaluate(item):
                d,f,anchor,val,tag,q,fn,gold,arm=item;db=d['db']
                bodies=[numeric_table(d,q,k,arm,client) if arm in ('relation','typed_table') else scal.newbody(d,q,k,arm,val,client) for k in range(7)]
                ss=[bind_output(b,'n',anchor) for b in bodies];flags=[e.run.grade(db,s,gold) for s in ss];w=e.run.select(db,ss)
                conn=sqlite3.connect(':memory:');conn.executescript(d['ddl']);conn.execute('CREATE TABLE last_result(n INTEGER)')
                valid=[True]*7
                for n in (0,3,8):
                    conn.execute('DELETE FROM last_result');conn.execute('INSERT INTO last_result VALUES(?)',(n,))
                    valid=[v and e.chk.run_sql(conn,b)==[(fn(n),)] for v,b in zip(valid,bodies)]
                conn.close()
                return dict(panel=label,family=f,kind=tag,arm=arm,value=val,q=q,body=bodies,y=w is not None and flags[w],cov=any(flags),passes=sum(valid))
            with concurrent.futures.ThreadPoolExecutor(18) as workers:results.extend(workers.map(evaluate,tasks))
            (e.HERE/'scalar_new.json').write_text(json.dumps(results,indent=1))
if __name__=='__main__':run()
