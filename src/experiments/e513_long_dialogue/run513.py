import concurrent.futures,json,re,sqlite3,sys,time
from collections import Counter
from functools import lru_cache
from pathlib import Path
import httpx
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e504_*'))))
from exchange import query
MODES=('Answer directly.','Plan the relational operations before answering.','Check entity grain and duplicates.','Resolve references before selecting fields.','Check filters and their scope.','Start from the requested output and work backward.','Check joins and missing related records.')
@lru_cache(50000)
def execute(db,world,sql):
    if not re.match(r'^\s*(SELECT|WITH)\b',sql,re.I):return None
    conn=sqlite3.connect((HERE/'worlds'/f'{db}-{world}.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        end=time.monotonic()+2
        conn.execute('PRAGMA query_only=ON');conn.set_progress_handler(lambda:int(time.monotonic()>end),1000)
        cur=conn.execute(sql);rows=cur.fetchmany(5001)
        if len(rows)<=5000:return len(cur.description),tuple(sorted((tuple(r) for r in rows),key=repr))
    except sqlite3.Error:pass
    finally:conn.close()
def select(db,sqls):
    sigs=[execute(db,0,s) for s in sqls];counts=Counter(s for s in sigs if s is not None)
    if counts:return next(i for i,s in enumerate(sigs) if s is not None and counts[s]==max(counts.values()))
def grade(db,s,g):
    return all(execute(db,w,g) is not None and execute(db,w,s)==execute(db,w,g) for w in range(4))
def run():
    docs=json.loads((HERE/'dialogues.json').read_text());cache=HERE/'cache';cache.mkdir(exist_ok=True)
    hist=[[] for _ in docs];out=[]
    with httpx.Client(trust_env=False,timeout=150) as client,concurrent.futures.ThreadPoolExecutor(26) as pool:
        for t in range(7):
            jobs={};links=[]
            for i,d in enumerate(docs):
                ts=d['turns']
                if t>=len(ts):continue
                final=t==len(ts)-1; arms=('base','private','shared','single') if final else ('base',)
                q=ts[t]['q'];db=d['db']
                match=re.search(r'Back to the ([^:]+):',q,re.I)
                pos=next((j for j,v in enumerate(ts[:t]) if match and ('the '+match[1]+',') in v['q']),None)
                eligible=[]
                if pos is not None:
                    prev=hist[i][pos];winner=select(db,prev)
                    if winner is not None:
                        win=execute(db,0,prev[winner]); diss=[k for k,s in enumerate(prev) if execute(db,0,s)!=win]
                        if len(diss)<=3:eligible=diss
                for a in arms:
                    for k,mode in enumerate(MODES):
                        history=[{'user':ts[j]['q'],'your_query':h[k]} for j,h in enumerate(hist[i])]
                        ctx=dict(schema=d['ddl'],history=history,current_user=q)
                        if pos is not None and a!='base':
                            donor=winner if (a=='shared' and k in eligible) or (a=='single' and k in eligible[:1]) else k
                            ctx['referenced_list_query']={'user':ts[pos]['q'],'candidate_sql':hist[i][pos][donor]}
                        prompt=json.dumps(ctx)
                        key=(k,prompt)
                        jobs[key]=dict(model='Qwen3-8B',messages=[dict(role='system',content=mode+' Answer the current request in SQLite. Previous queries are provisional. Return one complete fenced sql query.'),dict(role='user',content=prompt)],temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False))
                        links.append((i,a,k,key))
            def call(key):
                return query(jobs[key],8017+key[0]%2,cache,client)[1]['sql']
            keys=list(jobs);values=dict(zip(keys,pool.map(call,keys)))
            groups={}
            for i,a,k,key in links:groups.setdefault((i,a),[]).append(values[key])
            for (i,a),sqls in groups.items():
                d=docs[i];g=d['turns'][t]['gold'];db=d['db']
                if a=='base':hist[i].append(sqls)
                flags=[grade(db,s,g) for s in sqls];rep=select(db,sqls)
                out.append(dict(family=d['family'],condition=d['condition'],turn=t+1,final=t+1==len(d['turns']),arm=a,sqls=sqls,flags=flags,chosen=rep,y=rep is not None and flags[rep]))
            tmp=HERE/'predictions.tmp';tmp.write_text(json.dumps(out));tmp.replace(HERE/'predictions.json')
            print(t,len(jobs),len(out),flush=True)
if __name__=='__main__':run()
