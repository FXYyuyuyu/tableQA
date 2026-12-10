from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import requests
from sqlglot import exp

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
spec_path=EXPS/'e432_projection_omission/evaluate.py'
import importlib.util
spec=importlib.util.spec_from_file_location('projection_diagnostic',spec_path)
di=importlib.util.module_from_spec(spec);spec.loader.exec_module(di)

SYSTEM=('Choose the ordered output columns needed to answer the last database question. '
        'The given query skeleton already determines the rows. Only choose the displayed attributes, '
        'respecting clarifications in the dialogue. Return only a JSON list of exact field names from '
        'the list. Return ["*"] only for an explicit request for every column. If the question does '
        'not determine the projection or requires an expression, return [].')


def fields_for(q,schema):
    bind=di.tables(q)
    if not bind:return {}
    return {table+'.'+name:(alias,name) for table,alias in bind.items() for name in schema[table]}


def canonical(value,fields):
    if not isinstance(value,list) or not all(isinstance(x,str) for x in value):return ()
    if value==['*']:return ('*',)
    names={k.casefold():k for k in fields}
    if not value or len(value)>len(fields) or any(v.casefold() not in names for v in value):return ()
    parsed=tuple(names[v.casefold()] for v in value)
    return parsed if len(set(parsed))==len(parsed) else ()


def propose(sql,q,fields,picks):
    if not picks:return sql
    if picks==('*',):
        if len(q.expressions)==1 and isinstance(q.expressions[0],exp.Star):return sql
        cols=[exp.Star()]
    else:
        old=[]
        for c in q.expressions:
            if not isinstance(c,exp.Column) or c.is_star:break
            matches=[k for k,(alias,name) in fields.items() if name.lower()==c.name.lower() and
                     (not c.table or c.table.lower()==alias.lower())]
            if len(matches)!=1:break
            old.append(matches[0])
        if tuple(old)==picks:return sql
        cols=[exp.column(fields[k][1],table=fields[k][0],quoted=True) for k in picks]
    return q.select(*cols,append=False).sql(dialect='sqlite')


def ask(job):
    name,ds,did,dialog,skeleton,ordered=job
    path=OUT/'answers'/(name+'.json')
    user=json.dumps(dict(user_questions=dialog,current_row_selection=skeleton,available_output_columns=ordered),ensure_ascii=False)
    body=dict(model='Qwen3-8B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)],
              temperature=0,seed=433,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False))
    fingerprint=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    if path.exists():
        assert di.read(path)['fingerprint']==fingerprint
        return
    port=8017+int(hashlib.sha256(f'{ds}|{did}'.encode()).hexdigest(),16)%2
    for attempt in range(3):
        try:
            res=requests.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body,timeout=90)
            res.raise_for_status();break
        except requests.RequestException:
            if attempt==2:raise
    packet=res.json()
    c=packet['choices'][0]
    raw=c['message']['content'] or ''
    try:
        parsed=json.loads(raw) if c['finish_reason']=='stop' else []
    except ValueError:
        parsed=[]
    di.write(path,dict(fingerprint=fingerprint,raw=raw,parsed=parsed,usage=packet['usage']))


def panel(split,ds):
    source=list(di.rows(split,ds))
    selected=di.read(EXPS/'e422_observed_exclusion'/f'paired_{split}_{ds}.json')
    assert len(selected)==len(source)
    catalog=di.catalog(ds)
    history=defaultdict(list)
    items=[]
    for inp,r in zip(source,selected):
        key=inp['did'],inp['tid'],inp['db']
        assert key==(r['did'],r['tid'],r['db'])
        did,j,db=key
        qs=history[did]
        assert len(qs)==j
        qs.append(inp['q'])
        q=di.simple(r['sql']) if j else None
        if q is None:continue
        fields=fields_for(q,catalog[db])
        if not fields or len(fields)>80:continue
        skeleton=q.select(exp.column('__OUTPUT__'),append=False).sql(dialect='sqlite')
        items.append(dict(did=did,tid=j,db=db,qs=qs.copy(),sql=r['sql'],skeleton=skeleton,fields=fields))
    return items


def main(split):
    (OUT/'answers').mkdir(exist_ok=True)
    jobs=[]
    for ds in ('sparc','cosql'):
        cases=panel(split,ds)
        di.write(OUT/f'panel_{split}_{ds}.json',cases)
        for c in cases:
            for arm,fields in [('forward',list(c['fields'])),('reverse',list(reversed(c['fields'])))]:
                name=f"{split}-{ds}-{c['did']}-{c['tid']}-{arm}"
                jobs.append((name,ds,c['did'],c['qs'],c['skeleton'],fields))
        print(ds,len(cases),flush=True)
    with ThreadPoolExecutor(32) as pool:list(pool.map(ask,jobs))


if __name__=='__main__':
    main('train')
