"""Matched generation with or without a real entity's contrasting display."""
import concurrent.futures
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from functools import lru_cache

import httpx
from audit import BASE, HERE, base_slots, dbpath, primary_key, read, sources
from run import signature, exp, sqlglot

ARMS=('control','witness')
INSTRUCTION = ('Answer the current request in SQLite. Determine which entity one answer row denotes, '
               'which attributes to return and whether equal displayed values should repeat. '
               'If given example displays, they are unordered observations, not endorsements. '
               'Use only fields and restrictions justified by the dialogue. Return one fenced SQL query.')

def generated_signature(ds,db,sql):
    try:
        statements=sqlglot.parse(sql,read="sqlite")
        if len(statements)==1 and isinstance(statements[0],exp.Query):
            return signature(ds,db,sql)
    except (sqlglot.errors.SqlglotError,sqlite3.Warning):
        return None


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()

@lru_cache(None)
def ddl(ds,db):
    con=sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        return [s for s, in con.execute("select sql from sqlite_master where type='table' and name not like 'sqlite_%' order by name")]
    finally:
        con.close()

def run(ds,split,scope="panel"):
    cases=read(HERE/f'audit_{split}_{ds}.json')['cases']
    # Select before reading labels, one turn per dialogue.
    ordered=sorted((c for c in cases if c['witnesses']),key=lambda c:digest([502,ds,split,c['did'],c['tid']]))
    panel=[];used=set()
    for c in ordered:
        if c['did'] not in used:
            used.add(c['did']);panel.append(c)
            if len(panel)==24:break
    if scope=="all":
        panel=ordered
    elif scope!="panel":
        raise ValueError(scope)
    suffix="_all" if scope=="all" else ""
    _,base,pool,meta=sources(ds,split)
    features=read(BASE/f'features_{split}_{ds}.json')
    slots=list(base_slots(ds,split,features))
    cache=HERE/'cache';cache.mkdir(exist_ok=True)
    requests=[]
    for c in panel:
        i,db=c['i'],c['db'];t=c['tid']
        assert base[i-t]['tid']==0 and base[i-t]['did']==base[i]['did']
        prior=base[i-1]['sql'] if slots[i-1] is None else pool[i-1]['sqls'][slots[i-1]]
        ctx=dict(schema=ddl(ds,db),earlier_user_turns=[r['q'] for r in meta[i-t:i]],previous_submission=prior)
        w=min(c['witnesses'],key=lambda z:digest([i,z['kind'],z['keys'],z['displays']]))
        displays=sorted(w['displays'],key=lambda v:digest([ds,i,v]))
        pk={t:primary_key(ds,db,t) for t in w['tables']}
        card=dict(entity_keys=[{t:row[start:start+n] for t,(start,n) in w['tables'].items()} for row in w['keys']],
                  key_columns=pk,display_options=displays,
                  values_note='Values align to the listed entity keys before output deduplication.')
        if w['in_previous']:card['scope']='The listed entities occur in all checked prior result interpretations.'
        for arm in ARMS:
            visible=dict(ctx)
            if arm=='witness':visible['entity_observation']=card
            body=dict(model='Qwen3-8B',messages=[dict(role='system',content=INSTRUCTION),
                dict(role='user',content=json.dumps(visible)+'\nCURRENT REQUEST:\n'+meta[i]['q'])],
                temperature=0,top_p=1,max_tokens=1024,chat_template_kwargs=dict(enable_thinking=False))
            requests.append((i,arm,8017+int(c['did'])%2,body))
    def call(item):
        i,arm,port,body=item
        path=cache/(digest([port,body])+'.json')
        if not path.exists():
            for attempt in range(3):
                try:
                    res=httpx.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body,timeout=180,trust_env=False)
                    res.raise_for_status();break
                except httpx.HTTPError:
                    if attempt==2:raise
                    time.sleep(2**attempt)
            choice=res.json()['choices'][0];answer=(choice['message']['content'] or '').split('</think>')[-1]
            blocks=re.findall(r'```(?:sql|sqlite)?\s*(.*?)```',answer,re.I|re.S)
            raw=blocks[-1].strip() if blocks else answer.strip() if re.match(r'^\s*(SELECT|WITH)\b',answer,re.I) else ''
            path.write_text(json.dumps(dict(raw=raw,finish=choice['finish_reason'],answer=answer)))
        return i,arm,path.stem,read(path)
    with concurrent.futures.ThreadPoolExecutor(10) as workers:
        generated=list(workers.map(call,requests))
    finalize(ds,split,generated,base,pool,meta,features,slots,suffix)

def finalize(ds,split,generated,base,pool,meta,features,slots,suffix,arms=ARMS):
    fix=HERE/f'raw_{split}_{ds}{suffix}.json'
    raw=json.dumps([(v['raw'],base[i]['db']) for i,arm,key,v in generated])
    if not fix.exists() or fix.read_text()!=raw or not fix.with_suffix('.fixed').exists():
        fix.write_text(raw)
        subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(fix),ds],check=True)
    sqls=read(fix.with_suffix('.fixed'))
    jobs=[(split,ds,base[i]['db'],sql,meta[i]['gold']) for (i,arm,key,v),sql in zip(generated,sqls)]
    path=HERE/f'jobs_{split}_{ds}{suffix}.json';path.write_text(json.dumps(sorted({j for j in jobs if j[3]})))
    if not path.with_suffix('.labels').exists() or {tuple(k) for k,v in read(path.with_suffix('.labels'))}!=set(j for j in jobs if j[3]):
        subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(path)],check=True)
    grades={tuple(k):v for k,v in read(path.with_suffix('.labels'))}
    rows={};counts={a:Counter() for a in arms}
    for (i,arm,key,v),job in zip(generated,jobs):
        sql,db=job[3],job[2];r=features[i];inc=base[i]['sql'] if slots[i] is None else pool[i]['sqls'][slots[i]]
        orig=bool(r['base'] if slots[i] is None else r['flags'][slots[i]])
        y=bool(grades.get(job,{}).get('ts'));votes=Counter()
        sigs=[signature(ds,db,s) for s in pool[i]['sqls']]
        votes.update(s for s in sigs if s is not None)
        result=generated_signature(ds,db,sql);old=signature(ds,db,inc)
        winner=orig
        if votes and old in votes and result is not None and result!=old and votes[old]==max(votes.values()):
            votes[result]+=1
            if votes[result]>votes[old]:
                winner=bool(r['flags'][sigs.index(result)]) if result in sigs else y
        record=rows.setdefault(i,dict(base=orig,covered=any(r['flags']),did=r['did'],tid=r['tid'],db=db))
        record[arm]=dict(key=key,sql=sql,y=y,submitted=winner)
        n=counts[arm];n['correct']+=y;n['new_cover']+=y and not record['covered']
        n['wins']+=winner and not orig;n['losses']+=orig and not winner
        n['wrong_pairs']+=sum(result is not None and result==s and not f and not y for s,f in zip(sigs,r['flags']))
        n['cut']+=v['finish']=='length'
    def flips(metric):
        return [sum(r[a][metric] and not r[b][metric] for r in rows.values()) for a,b in [('witness','control'),('control','witness')]]
    out=dict(n=len(rows),blind=sum(not r['covered'] for r in rows.values()),counts=counts,rows=rows)
    if arms==ARMS:
        out.update(slot_paired=flips('y'),submission_paired=flips('submitted'))
    (HERE/f'generation_{split}_{ds}{suffix}.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
    print(ds,split,{k:v for k,v in out.items() if k!='rows'},flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])
