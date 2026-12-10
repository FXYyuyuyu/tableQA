from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sqlite3
import sys

import requests

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e422_observed_exclusion'))
from replay import read,write,ROOT,rows,summarize
from guard import submit
from exclusion_sql import parse_exclusion
from sqlglot import exp
from run import schema,transcript

MODES=('direct','witness')
SYSTEM='Classify the intended scope of exclusion in the final user question. VALUE means remove a displayed value entirely whenever it is associated with an excluded entity. ENTITY means exclude individual entities and report the requested properties of remaining entities. UNKNOWN means the wording is insufficient. Return exactly VALUE, ENTITY, or UNKNOWN.'


@lru_cache(None)
def unique_keys(database,table):
    quoted='"'+table.replace('"','""')+'"'
    with closing(sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)) as con:
        pk={r[1].lower() for r in con.execute('PRAGMA table_info('+quoted+')') if r[5]}
        keys=[pk] if pk else []
        for r in con.execute('PRAGMA index_list('+quoted+')'):
            if not r[2] or r[4]:
                continue
            idx='"'+r[1].replace('"','""')+'"'
            cols=[v[2] for v in con.execute('PRAGMA index_info('+idx+')')]
            if cols and all(cols):
                keys.append({v.lower() for v in cols})
    return pk,keys


def scope(database,sql):
    parsed=parse_exclusion(sql)
    if not parsed:return None
    root,_,anchor,_=parsed
    source=root.args.get('from_') or root.args.get('from')
    if not source or not isinstance(source.this,exp.Table) or root.args.get('joins'):
        return None
    table=source.this.name
    pk,keys=unique_keys(database,table)
    fields=[c.name for c in root.expressions]
    key=anchor.this.this.name
    if pk!={key.lower()} or any(unq<={v.lower() for v in fields} for unq in keys) or '*' in fields:
        return None
    return table,key,', '.join(fields)


def judge(mode,context,ident):
    table,key,fields=ident
    user=f'{context}\nEntity table: {table}. Identity key: {key}. Requested output fields: {fields}.'
    if mode=='witness':
        user+=(f'\nSuppose two rows of {table} satisfy the other outer conditions. They have different '
               f'{key} values but identical output ({fields}). Exactly one identity meets the exclusion condition. '
               'Would the other row still supply its output value? If yes answer ENTITY; if the shared value should disappear, answer VALUE; otherwise answer UNKNOWN.')
    digest=hashlib.sha256((SYSTEM+'\n'+user).encode()).hexdigest()
    path=OUT/'answers'/(digest+'.json')
    if not path.exists():
        port=8017+int(digest[:8],16)%2
        payload=dict(model='Qwen3-8B',temperature=0,seed=423,max_tokens=32,
                     chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)])
        result=requests.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=payload,timeout=90)
        result.raise_for_status()
        packet=result.json(); answer=packet['choices'][0]['message']['content'].strip()
        write(path,dict(answer=answer,input=user,usage=packet['usage']))
    return read(path)['answer']


def dataset(split,ds):
    if split in ('transfer','new'):
        d=(EXPS/'e420_exclusion_transfer' if split=='transfer' else EXPS/'e422_observed_exclusion/new_panel')
        r=read(d/f'paired_{ds}.json')
        return r,{(t['did'],t['tid']):t['after'] for t in r if t['changed']}
    r=list(rows(split,ds))
    pool=read(EXPS/'e418_exclusion'/f'cases_{split}_{ds}.json')
    return r,{(t['did'],t['tid']):t['scores']['difference'] for t in pool}


def main():
    (OUT/'answers').mkdir(exist_ok=True)
    report={}
    for split in ('train','dev','transfer','new'):
        report[split]={}
        for ds in ('sparc','cosql'):
            source,labels=dataset(split,ds)
            queries=defaultdict(list)
            grouped=defaultdict(list)
            contexts={}
            jobs=set()
            guard_state={}
            for r in source:
                d,j,db=r['did'],r['tid'],r['db']
                database=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
                queries[d].append(r['q']); grouped[d].append(r)
                _,sig,_=submit(r['q'],r['sql'],database,guard_state.get(d))
                guard_state[d]=sig
                ident=scope(database,r['sql']) if sig else None
                if ident:
                    args=(schema(ds,db)[0]+'\n'+transcript(queries[d]),ident)
                    contexts[d,j]=args
                    jobs.update((m,*args) for m in MODES)
            with ThreadPoolExecutor(12) as pool:
                decisions=dict(zip(sorted(jobs),pool.map(lambda args:judge(*args),sorted(jobs))))
            outputs={}
            modes=('guard',*MODES)
            for mode in modes:
                state={}; events={}; history=[]; counts=Counter()
                for r in source:
                    d,j,db=r['did'],r['tid'],r['db']
                    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
                    s,sig,reason=submit(r['q'],r['sql'],path,state.get(d))
                    if sig and mode!='guard' and (d,j) in contexts:
                        answer=decisions[(mode,*contexts[d,j])]
                        counts[answer]+=1
                        if answer!='VALUE':
                            s,sig=r['sql'],None
                    state[d]=sig
                    lab=labels[d,j] if sig else r['labels']
                    if sig:events[d,j]={'scores':{'m':lab}}
                    history.append(dict(did=d,tid=j,db=db,sql=s,after=lab,changed=sig is not None))
                outputs[mode]=history
                entry=dict(relative_to_base=summarize(grouped,events,'m'),judgments=counts,changed=len(events))
                if mode!='guard':
                    base=defaultdict(list); compared={}
                    for r,g,new in zip(source,outputs['guard'],history):
                        base[r['did']].append(dict(r,labels=g['after']))
                        compared[r['did'],r['tid']]={'scores':{'m':new['after']}}
                    entry['relative_to_guard']=summarize(base,compared,'m')
                report[split][ds,mode]=entry
                print(split,ds,mode,dict(counts),entry['relative_to_base']['counts'],flush=True)
                write(OUT/f'paired_{split}_{ds}_{mode}.json',history)
        report[split]={f'{ds}_{mode}':v for (ds,mode),v in report[split].items()}
        write(OUT/'report.json',report)

if __name__=='__main__':
    main()
