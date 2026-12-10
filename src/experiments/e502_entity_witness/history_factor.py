"""Cross access to prior SQL and its observed output header on label-blind prefixes."""
import concurrent.futures
import hashlib
import json
import re
import sqlite3
import sys
import time
import httpx
from generate import BASE,HERE,base_slots,dbpath,ddl,digest,finalize,read,sources

ARCHIVE=next(HERE.parent.glob('e499_*'))
ARMS=('questions','header','sql','sql_header')

def prefix(ds,split,features):
    if split=='dev':
        return [r['i'] for r in read(ARCHIVE/f'panel_natural_{ds}.json')['rows']]
    order=sorted((i for i,r in enumerate(features) if r['tid']),key=lambda i:digest([502,'natural',ds,i]))
    seen=set();rows=[]
    for i in order:
        if features[i]['did'] not in seen:
            seen.add(features[i]['did']);rows.append(i)
            if len(rows)==48:break
    return rows


def header(ds,db,sql):
    con=sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True)
    end=time.monotonic()+2
    con.set_progress_handler(lambda:int(time.monotonic()>end),10000)
    try:
        cursor=con.execute(sql)
        if cursor.description:return [c[0] for c in cursor.description]
    except sqlite3.Error:
        pass
    finally:con.close()


def experiment(ds,split):
    _,base,pool,meta=sources(ds,split)
    features=read(BASE/f'features_{split}_{ds}.json')
    slots=list(base_slots(ds,split,features))
    rows=prefix(ds,split,features);requests=[]
    for i in rows:
        r=features[i];db=r['db'];tid=r['tid']
        assert base[i-tid]['did']==base[i]['did'] and not base[i-tid]['tid']
        previous=base[i-1]['sql'] # Exact archived e499 generator input.
        cols=header(ds,db,previous)
        for arm in ARMS:
            ctx=dict(schema='\n'.join(ddl(ds,db)),earlier_user_turns=[m['q'] for m in meta[i-tid:i]])
            if arm in ('sql','sql_header'):ctx['previous_submission']=previous
            if arm in ('header','sql_header') and cols:ctx['previous_output_columns_in_order']=cols
            segments=[s.strip() for s in meta[i]['q'].split('|') if s.strip()]
            body=dict(model='Qwen3-8B',messages=[dict(role='system',content='Answer the current request at the end. Previous turns establish context. Return only one SQLite query in a fenced sql block.'),dict(role='user',content=json.dumps(ctx)+'\nCURRENT REQUEST (including any clarification):\n'+'\n'.join(segments))],temperature=0,top_p=1,max_tokens=1792,chat_template_kwargs=dict(enable_thinking=False))
            requests.append((i,arm,8017+int(r['did'])%2,body))
    def call(item):
        i,arm,port,body=item
        key=hashlib.sha256(json.dumps([port,body],sort_keys=True).encode()).hexdigest()
        historical=ARCHIVE/'cache'/(key+'.json')
        path=HERE/'cache'/(key+'.json')
        if historical.exists():
            v=read(historical)
            return i,arm,key,dict(raw=v['sql'],finish=v['finish'])
        if arm=='sql' and split=='dev':
            raise AssertionError('Archived e499 control request did not match')
        if not path.exists():
            for attempt in range(3):
                try:
                    res=httpx.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body,timeout=180,trust_env=False)
                    res.raise_for_status();break
                except httpx.HTTPError:
                    if attempt==2:raise
                    time.sleep(2**attempt)
            c=res.json()['choices'][0];txt=(c['message']['content'] or '').split('</think>')[-1]
            block=re.findall(r'```(?:sql|sqlite)?\s*(.*?)```',txt,re.I|re.S)
            raw=block[-1].strip() if block else txt.strip() if re.match(r'^\s*(SELECT|WITH)\b',txt,re.I) else ''
            path.write_text(json.dumps(dict(raw=raw,finish=c['finish_reason'])))
        return i,arm,key,read(path)
    with concurrent.futures.ThreadPoolExecutor(10) as workers:
        generated=list(workers.map(call,requests))
    finalize(ds,split,generated,base,pool,meta,features,slots,'_factors',arms=ARMS)

if __name__=='__main__':experiment(*sys.argv[1:])
