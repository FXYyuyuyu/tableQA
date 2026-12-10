"""Teacher-forced scoring of the observed question against the two leading executions."""
import concurrent.futures
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e501_*'))))
from run import BASE,base_slots,read,sources,signature
from build import components,dbpath

MODES=('full','no_result','no_history')
MODEL='Qwen3-8B'


def execution(ds,db,sql):
    con=sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True)
    end=time.monotonic()+4
    con.set_progress_handler(lambda:int(time.monotonic()>end),10000)
    try:
        cursor=con.execute(sql)
        if cursor.description is None:return dict(status='unavailable')
        cols=[c[0] for c in cursor.description]
        rows=cursor.fetchmany(20001)
        return dict(columns=cols,row_count=len(rows) if len(rows)<=20000 else '>20000',
                    preview=[[str(x)[:80] if x is not None else None for x in row] for row in rows[:3]])
    except (sqlite3.Error,sqlite3.Warning):
        return dict(status='unavailable')
    finally:
        con.close()


def records(ds,split):
    fs=read(BASE/f'features_{split}_{ds}.json')
    _,base,pool,meta=sources(ds,split)
    assert len(fs)==len(base)==len(pool)==len(meta)
    out=[]
    for i,(f,b,p,m,k) in enumerate(zip(fs,base,pool,meta,base_slots(ds,split,fs))):
        did,tid,db=f['did'],f['tid'],f['db']
        assert all((str(d['did']),d['tid'])==(str(did),tid) for d in (b,p,m))
        if not tid: history=[]
        own=p['sqls'][k] if k is not None else b['sql']
        base_y=bool(f['base'] if k is None else f['flags'][k])
        groups=f['g'][:2];inc=-1; reps=[]
        for j,g in enumerate(groups):
            incumbent=(k in g['slots']) if k is not None else g['base']
            idx=g['slots'][0]
            sql=own if incumbent else p['sqls'][idx]
            if incumbent:inc=j
            reps.append(dict(sql=sql,y=base_y if incumbent else bool(f['flags'][idx]),votes=len(g['slots']),
                             result=execution(ds,db,sql) if len(groups)==2 else None))
        pure=False
        if len(reps)==2:
            a,b2=[components(ds,db,r['sql']) for r in reps]
            pure=bool(a and b2 and a[0]!=b2[0] and a[1:]==b2[1:])
        out.append(dict(i=i,did=did,tid=tid,db=db,base=base_y,inc=inc,reps=reps,pure=pure,
                        q=m['q'],history=history.copy()))
        history.append(m['q'])
    return out


def texts(r,j,mode):
    rep=r['reps'][j]
    pieces=['Reconstruct the database user request answered by the SQLite query.','Database: '+r['db']]
    if mode!='no_history' and r['history']:
        pieces.append('Earlier dialogue turns: '+json.dumps(r['history'],ensure_ascii=False))
    pieces.append('SQL: '+rep['sql'])
    if mode!='no_result':
        pieces.append('Observed result: '+json.dumps(rep['result'],ensure_ascii=False))
    pieces.append('User request:')
    return '\n'.join(pieces),' '+r['q'].strip()


def exact_scores(rows,ds,split):
    tok=Tokenizer.from_file('/data/fxy/models/qwen3-8b/tokenizer.json')
    cache=HERE/f'forward_{split}_{ds}.jsonl'
    scores={v[0]:v[1] for v in (json.loads(l) for l in cache.read_text().splitlines())} if cache.exists() else {}
    jobs={};lookup=[]
    for r in rows:
        if len(r['reps'])!=2:continue
        for j,rep in enumerate(r['reps']):
            rep['scores']={}
            for mode in MODES:
                prefix,target=texts(r,j,mode)
                key=hashlib.sha256(json.dumps([prefix,target]).encode()).hexdigest()
                lookup.append((rep,mode,key))
                if key not in jobs and key not in scores:
                    suffix=tok.encode(target,add_special_tokens=False).ids
                    ids=tok.encode(prefix,add_special_tokens=False).ids+suffix
                    assert suffix and len(ids)<16384
                    jobs[key]=(ids,len(suffix))
    tasks=list(jobs)
    batches=[tasks[i:i+8] for i in range(0,len(tasks),8)]
    def score(item):
        n,keys=item
        url=f'http://127.0.0.1:{8017+n%2}/v1/completions'
        payload=dict(model=MODEL,prompt=[jobs[k][0] for k in keys],echo=True,max_tokens=0,temperature=0,logprobs=0)
        for attempt in range(3):
            try:
                data=client.post(url,json=payload);data.raise_for_status();res=data.json();break
            except httpx.HTTPError:
                if attempt==2:raise
                time.sleep(2**attempt)
        result={}
        assert len(res['choices'])==len(keys)
        for c in res['choices']:
            key=keys[c['index']];ids,nq=jobs[key]
            lp=c['logprobs']['token_logprobs']
            assert len(lp)==len(ids) and len(lp[-nq:])==nq
            result[key]=sum(lp[-nq:])/nq
        return result
    with httpx.Client(trust_env=False,timeout=180) as client,cache.open('a') as sink,concurrent.futures.ThreadPoolExecutor(6) as ex:
        for result in ex.map(score,enumerate(batches)):
            for k,v in result.items():sink.write(json.dumps([k,v])+'\n')
            sink.flush();scores.update(result)
    for rep,mode,key in lookup:rep['scores'][mode]=scores[key]
    return rows

def run(ds,split):
    rows=exact_scores(records(ds,split),ds,split)
    (HERE/f'scored_{split}_{ds}.json').write_text(json.dumps(rows,ensure_ascii=False))
    print(ds,split,len(rows),sum(len(r['reps'])==2 for r in rows),flush=True)

if __name__=='__main__':run(*sys.argv[1:])
