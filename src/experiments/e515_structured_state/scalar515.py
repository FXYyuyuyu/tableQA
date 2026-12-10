import concurrent.futures,json,re
import httpx
import run515 as e
from continuation514 import continuation
from continuation514 import bind as bind_output
from nextrepair514 import errors
from run513 import execute,grade,select

def newbody(d,q,k,arm,value,client):
    ctx=dict(history_questions=[x['q'] for x in d['turns']],current_request=q,schema=d['ddl'],
             prior_output=dict(shape='one numeric answer',origin='numeric value displayed for the previous request',
                               sqlite_parameter=':displayed_number',type='INTEGER'))
    if arm=='number_value':ctx['prior_output']['current_database_value']=value
    pl=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),
            messages=[dict(role='system',content=e.run.MODES[k]+' SQLite provides the previous displayed number as a bound numeric parameter. Write a single read-only query returning the requested answer. Return one fenced sql query.'),dict(role='user',content=json.dumps(ctx))])
    sql=e.sql_text(e.model(pl,k,client)['text'] or '')
    pattern=r"""'(?:''|[^'])*'|"(?:""|[^"])*"|--[^\n]*|/\*.*?\*/|:displayed_number\b"""
    return re.sub(pattern,lambda m:'(SELECT n FROM last_result)' if m[0]==':displayed_number' else m[0],sql,flags=re.S)
def main():
    out=[]
    for cohort,folder,label in [('first','fresh','explore'),('second','confirm','confirm'),('third','prospective','prospective')]:
        src=e.PREV/folder;e.run.HERE=src;e.run.execute.cache_clear()
        docs={d['family']:d for d in e.chk.read(src/'dialogues.json')}
        views={v['family']:v['private']['sqls'] for v in e.chk.read(src/'views.json')}
        checked={r['family']:r for r in e.chk.read(e.PREV/f'strict_{label}.json')}
        records=e.chk.read((src if label=='prospective' else e.PREV)/'continuation.json')
        jobs={};tasks=[]
        with httpx.Client(timeout=150,trust_env=False) as client,concurrent.futures.ThreadPoolExecutor(16) as pool:
            for r in records:
                f=r['family']
                if f not in docs:continue
                d=docs[f];db=d['db'];ck=checked[f];cols=continuation(d['turns'][-1]['q'])[0]
                a=views[f][ck['checked_slot']] if ck['checked_slot'] is not None else ''
                b=ck['cross_child']['sql'] if ck['cross']['accepted'] else a
                for source,anchor in [('checked',a),('cross',b)]:
                    value=execute(db,0,anchor) if anchor else None
                    valid=bool(value is not None and value[0]==1 and len(value[1])==1 and type(value[1][0][0]) in (int,float))
                    gate=bool(re.search(r'\bhow many members\b',d['turns'][-1]['q'],re.I) and 'that last' in r['q'].lower() and cols=='n' and valid)
                    entry=dict(family=f,cohort=cohort,kind=r['kind'],source=source,db=db,anchor=anchor,cols=cols,q=r['q'],gold=r['gold'],gate=gate,
                               variants={'relation':list(r['bodies']),'number':list(r['bodies']),'number_value':list(r['bodies'])})
                    tasks.append(entry)
                    if gate:
                        scalar=value[1][0][0]
                        for arm in ('number','number_value'):
                            for k in range(7):
                                # Both public sources can produce the identical prompt. Submit only once.
                                cachekey=(f,arm,k,None if arm=='number' else scalar)
                                if cachekey not in jobs:jobs[cachekey]=(pool.submit(newbody,d,r['q'],k,arm,scalar,client),[])
                                jobs[cachekey][1].append((entry,arm,k))
            for fut,refs in jobs.values():
                sql=fut.result()
                for entry,arm,k in refs:entry['variants'][arm][k]=sql
        for entry in tasks:
            db=entry['db'];gold=entry['gold'];anchor=entry['anchor'];cols=entry['cols']
            for arm,bs in entry['variants'].items():
                ss=[bind_output(b,cols,anchor) for b in bs];w=select(db,ss);flags=[grade(db,s,gold) for s in ss]
                if not anchor:
                    # An undefined public source falls back to the seven independent paths.
                    ss=[bind_output(b,cols,s) for b,s in zip(bs,views[entry['family']])]
                    w=select(db,ss);flags=[grade(db,s,gold) for s in ss]
                body_pass=sum(not errors(docs[entry['family']]['ddl'],cols,b) for b in bs) if entry['gate'] else None
                out.append(dict(family=entry['family'],kind=entry['kind'],source=entry['source'],arm=arm,gate=entry['gate'],
                                y=w is not None and flags[w],cov=any(flags),passes=body_pass,sqls=ss if entry['gate'] else None))
    (e.HERE/'scalar.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
