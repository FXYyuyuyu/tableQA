"""A causal six-plus-one panel: compare donor interpretations only at pivotal follow-ups."""
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import httpx

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e503_*'))))
from family import ARCH,BASE,ddl,generated_signature,read,setup,sig,summarize

ACTIVE=(1,2,4,5,6)
ARMS=('control','qwen','llama')

def selected(pool):
    votes=Counter(s for s,y in pool if s is not None)
    if not votes:return None
    peak=max(votes.values())
    return next(s for s,y in pool if s is not None and votes[s]==peak)

def fields(response):
    text=response.split('</think>')[-1]
    if '<think>' in text:return {}
    text=re.split(r'^\s*SQL\s*:',text,flags=re.M|re.I)[0]
    return {m[1].upper():m[2].strip()[:300] for m in re.finditer(r'^\s*(INTENT|OPERATION|COREF)\s*:\s*([^\n]+)',text,re.M|re.I)
            if not re.search(r'\bSELECT\b.+\bFROM\b',m[2],re.I)}

def query(body,port,cache,client):
    key=hashlib.sha256(json.dumps([port,body],sort_keys=True).encode()).hexdigest()
    path=cache/(key+'.json')
    if not path.exists():
        for attempt in range(3):
            try:
                resp=client.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body)
                resp.raise_for_status();break
            except httpx.HTTPError:
                if attempt==2:raise
                time.sleep(2**attempt)
        c=resp.json()['choices'][0];ans=(c['message']['content'] or '').split('</think>')[-1]
        blocks=re.findall(r'```(?:sql|sqlite)?\s*(.*?)```',ans,re.I|re.S)
        sql=blocks[-1].strip() if blocks else ans.strip() if re.match(r'^\s*(SELECT|WITH)\b',ans,re.I) else ''
        with tempfile.NamedTemporaryFile(mode='w',dir=cache,delete=False) as f:
            json.dump(dict(sql=sql,finish=c['finish_reason']),f)
        os.replace(f.name,path)
    return key,read(path)

def run(ds):
    rows=setup(ds)
    folder=next(HERE.parent.glob('e394*/audit_report.json'))
    name=read(folder)['datasets'][ds]['runs'][4]['run']
    with (HERE.parent.parent/'runs'/name/'traces.jsonl').open() as f:
        local={(str(r['dialog_id']),r['turn_id']):r for r in map(json.loads,f)}
    requests=[];cache=HERE/'cache';cache.mkdir(exist_ok=True)
    state=[];notes={}; stats=Counter()
    for r in rows:
        db,i=r['db'],r['i'];dsig=generated_signature(ds,db,r['donors']['llama'][0]);pairs=[(dsig,r['donors']['llama'][1])]
        pairs.extend((sig(ds,db,r['sql'][k]),r['flags'][k]) for k in ACTIVE)
        # Compact IDs keep only observed group identity in memory.
        unique={s:k for k,(s,y) in enumerate(pairs) if s is not None}
        compressed=[(unique.get(s),bool(y)) for s,y in pairs];winner=selected(compressed)
        can_flip=winner is None or any(selected(compressed+[(s,False)])!=winner for s,y in compressed if s is not None)
        active=bool(r['tid'] and can_flip)
        state.append((compressed,winner,active))
        if not active:continue
        did,tid=r['did'],r['tid'];ls=read(ARCH/'llama'/ds/f'{did}-0.json')[tid]
        qs=local[str(did),tid]
        assert ls['question']==r['q'] and ls['db_id']==db and qs['db_id']==db
        cards={'llama':fields(ls['response'] or ''),'qwen':fields(qs['response'] or ''),'control':{}}
        notes[i]=cards
        for arm in ARMS:
            ctx=dict(schema=ddl(ds,db),earlier_questions=[v['q'] for v in rows[i-tid:i]],current_request=r['q'])
            if cards[arm]:ctx['tentative_interpretation']=cards[arm]
            body=dict(model='Qwen3-8B',messages=[dict(role='system',content='Answer the current request in the dialogue using SQLite. If a tentative interpretation is supplied, use it only when supported by the user wording. Return one fenced SQL query.'),dict(role='user',content=json.dumps(ctx))],temperature=0,top_p=1,max_tokens=1024,chat_template_kwargs=dict(enable_thinking=False))
            requests.append((i,arm,8017+int(did)%2,body))
    def execute(item):
        i,a,port,body=item
        key,v=query(body,port,cache,client)
        return i,a,key,v
    with httpx.Client(trust_env=False,timeout=180) as client,concurrent.futures.ThreadPoolExecutor(16) as ex:
        output=list(ex.map(execute,requests))
    raw=HERE/f'raw_{ds}.json';rawtxt=json.dumps([(v['sql'],rows[i]['db']) for i,a,key,v in output])
    if not raw.exists() or raw.read_text()!=rawtxt or not raw.with_suffix('.fixed').exists():
        raw.write_text(rawtxt);subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(raw),ds],check=True)
    fixed=read(raw.with_suffix('.fixed'))
    jobs=[('dev',ds,rows[i]['db'],sql,rows[i]['gold']) for (i,a,key,v),sql in zip(output,fixed)]
    unique_jobs=set(j for j in jobs if j[3])
    path=HERE/f'jobs_{ds}.json';path.write_text(json.dumps(sorted(unique_jobs)))
    if not path.with_suffix('.labels').exists() or {tuple(k) for k,v in read(path.with_suffix('.labels'))}!=unique_jobs:
        subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(path)],check=True)
    grades={tuple(k):v['ts'] for k,v in read(path.with_suffix('.labels'))}
    new={(i,a):(j[3],bool(grades.get(j)),key) for (i,a,key,v),j in zip(output,jobs)}
    results=[];events=[]
    for r,(pairs,winner,active) in zip(rows,state):
        base=next((y for s,y in pairs if s is not None and s==winner),False)
        loc={k:r[k] for k in ('db','did','tid')}
        rec=dict(**loc,base=base,e498=r['y'],**dict.fromkeys(ARMS,base))
        if active:
            db,i=r['db'],r['i']
            six=[r['donors']['llama'][0]]+[r['sql'][k] for k in ACTIVE]
            group={sig(ds,db,s):g for s,(g,y) in zip(six,pairs) if g is not None}
            evidence={}
            for arm in ARMS:
                sql,y,key=new[i,arm];execution=generated_signature(ds,db,sql)
                code=group.get(execution,7) if execution is not None else None
                candidates=pairs+[(code,y)];win=selected(candidates)
                rec[arm]=next((v for k,v in candidates if k is not None and k==win),False)
                stats[arm+'_correct']+=y
                stats[arm+'_card']+=bool(notes[i][arm])
                evidence[arm]=dict(sql=sql,y=y,key=key)
            events.append(dict(i=i,**loc,notes=notes[i],receiver=evidence,outcome=rec))
        results.append(rec)
    def against(ref):
        return summarize([dict(db=r['db'],did=r['did'],tid=r['tid'],base=r[ref],**{a:r[a] for a in ARMS if a!=ref}) for r in results])
    out=dict(turns=len(rows),followups=sum(bool(r['tid']) for r in rows),triggered=len(notes),stats=stats,
             vs_six=against('base'),vs_control=against('control'),vs_qwen=against('qwen'),vs_e498=against('e498'),events=events)
    (HERE/f'exchange_{ds}.json').write_text(json.dumps(out,indent=1))
    print(ds,len(notes),out['vs_control'],out['vs_e498'],flush=True)

if __name__=='__main__':run(sys.argv[1])
