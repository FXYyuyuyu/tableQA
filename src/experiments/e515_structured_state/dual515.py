"""Recover both payloads from one response; no additional generation."""
from hashlib import sha256
import json
import run515 as e
import constrained515 as sc
from views513 import bind
from feedback514 import solve

def main():
    results=[]
    for label,folder,domains in e.COHORTS:
        e.run.HERE=folder;e.run.execute.cache_clear()
        ds={z[0]:z for z in domains};e.chk.domains.update(ds)
        docs={d['family']:d for d in e.chk.read(folder/'dialogues.json') if d['condition']=='far'}
        cons=e.chk.read(e.HERE/f'schema_{label}.json')
        allviews={k:[] for k in ('compiled','raw','dual')}
        output=[]
        for r in e.chk.read(e.HERE/f'{label}.json'):
            if r['tier']!='previous':continue
            d=docs[r['family']];domain=ds[d['db']];db=d['db'];key=domain[3];anchor=r['anchors'][0]
            payload,table=e.context(d,0,'operator',r['anchors'],domain)
            payload['response_format']=dict(type='json_schema',json_schema=dict(name='entity_activity',strict=True,schema=sc.SCHEMA))
            digest=sha256(json.dumps([8017,payload],sort_keys=True).encode()).hexdigest()
            response=e.chk.read(e.CACHE/(digest+'.json'))
            try:raw=json.loads(response['text'])['sql']
            except (ValueError,KeyError):raw=''
            compiled=cons[r['family']+'|previous']['0']['body']
            cx,_,tests=e.chk.fixture(d);cx.execute(f'CREATE TEMP TABLE {table}({key} INTEGER)')
            def passes(body):
                for ids,want in tests:
                    cx.execute(f'DELETE FROM {table}');cx.executemany(f'INSERT INTO {table} VALUES(?)',[(i,) for i in ids])
                    if e.chk.run_sql(cx,body)!=want:return False
                return True
            adopt=not passes(compiled) and passes(raw)
            cx.close()
            candidates=[bind(s,table,key,anchor) for s in (compiled,raw)]
            original=[r['variants']['bare'][str(k)] for k in range(1,7)]
            store=list(set(candidates+[z['sql'] for z in original]))
            cov=any(e.run.grade(db,s,r['gold']) for s in store)
            for a,b in [('compiled',compiled),('raw',raw),('dual',raw if adopt else compiled)]:
                sql=[bind(b,table,key,anchor)]+[z['sql'] for z in original]
                flag=[e.run.grade(db,s,r['gold']) for s in sql];w=e.run.select(db,sql)
                y=w is not None and flag[w]
                allviews[a].append(dict(family=r['family'],condition='far',body=[b]+[z['body'] for z in original],private=dict(y=y,flags=flag,sqls=sql,chosen=w)))
                output.append(dict(panel=label,family=r['family'],arm=a,switched=adopt,y=y,active_cov=any(flag),stored_cov=cov if a=='dual' else any(flag)))
        for arm,rows in allviews.items():
            info={z['family']:z for z in solve(rows,folder,domains,allow_feedback=False)}
            for r in output:
                if r['arm']==arm:
                    z=info[r['family']];r.update(checked=z['checked'],cross=z['cross']['y'],cross_cov=z['cross']['cov'])
        results.extend(output)
    (e.HERE/'dual.json').write_text(json.dumps(results,indent=1))
if __name__=='__main__':main()
