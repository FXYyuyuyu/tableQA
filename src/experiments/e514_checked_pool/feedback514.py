"""A single checked query repair, retaining all seven private candidates."""
import concurrent.futures,json,re,sys
from pathlib import Path
import httpx
import checked514 as ch
from views513 import bind
from run513 import query,execute,grade,select
HERE=ch.HERE
def solve(data,folder,domains,conditions=('far',),allow_feedback=True):
    ch.domains.update({d[0]:d for d in domains})
    docs={(d['family'],d['condition']):d for d in ch.read(folder/'dialogues.json')}
    base={(r['family'],r['condition'],r['turn']-1):r for r in ch.read(folder/'predictions.json') if r['arm']=='base'}
    cache=HERE/'feedback_cache';cache.mkdir(exist_ok=True)
    def case(v):
        f,c=v['family'],v['condition'];d=docs[f,c];db=d['db'];ts=d['turns'];pos=ch.anchor_position(d)
        root=base[f,c,pos]['sqls']; key=ch.domains[db][3];table=re.search(r'Back to the ([^:]+):',ts[-1]['q'])[1].replace(' ','_')
        con,expect,checks=ch.fixture(d)
        _,pt,_,pk,ct,_,col,region,*_=ch.domains[db]
        # Distinguish "any individual record >8" from "sum >8".
        area=re.search(r'in the (\w+) '+region,ts[pos]['q'])[1]
        year=int(re.search(r'\b20\d{2}\b',ts[pos]['q'])[0])
        con.execute(f'INSERT INTO {pt} VALUES(?,?,?)',(5,'member5',area))
        con.executemany(f'INSERT INTO {ct} VALUES(NULL,?,?,?)',[(5,year,5),(5,year,5)])
        expect=sorted(expect+[(5,)],key=repr)
        assert ch.run_sql(con,ts[pos]['gold'])==expect
        aa=[ch.run_sql(con,s)==expect and execute(db,0,s) is not None and execute(db,0,s)[0]==1 for s in root]
        con.execute(f'CREATE TEMP TABLE {table}({key} INTEGER)')
        def test(s):
            errors=[]
            for ids,want in checks:
                con.execute(f'DELETE FROM {table}');con.executemany(f'INSERT INTO {table} VALUES(?)',[(x,) for x in ids])
                got=ch.run_sql(con,s)
                if got!=want:errors.append(dict(members=ids,expected=want,actual=got))
            return errors
        gb=ts[-1]['gold'].replace(ts[pos]['gold'],f'SELECT {key} FROM {table}')
        assert not test(gb)
        bodies=v['body'];errors=[test(s) for s in bodies]
        valid=[k for k in range(7) if aa[k] and not errors[k]]
        own=v['private']; y0=own['y']
        checked_slot=own['chosen']
        if valid:
            index=select(db,[own['sqls'][k] for k in valid])
            checked_slot=valid[index] if index is not None else None
        obs=dict(family=f,cond=c,base=y0,checked=checked_slot is not None and own['flags'][checked_slot],checked_slot=checked_slot,base_cov=any(own['flags']),trigger=not valid)
        for arm in ('private','cross'):
            y=obs['checked'];cov=obs['base_cov'];calls=0;accepted=False
            # Only attempt a repair when a usable source exists. Equal one-call cap.
            if not valid and any(aa):
                anchors=[k for k in range(7) if aa[k]];a=anchors[select(db,[root[k] for k in anchors])]
                k=min(anchors if arm=='private' else range(7),key=lambda k:(len(errors[k]),k))
                anchor=root[k] if arm=='private' else root[a];body=bodies[k]
                if errors[k] and not allow_feedback:
                    obs[arm]=dict(y=y,cov=cov,calls=0,accepted=False)
                    continue
                if errors[k]:
                    context=dict(schema=d['ddl'],list_table=f'{table}({key})',request=ts[-1]['q'],prior_attempt=body,
                        test_database=dict(entities=[(j,('member'+str(j))) for j in range(1,6)],facts_in_2024=[(1,5),(1,7),(2,4)],description=f'Pairs in facts_in_2024 are ({key},{col}).'),
                        failed_examples=errors[k])
                    payload=dict(model='Qwen3-8B',messages=[dict(role='system',content='Repair the SQLite query to satisfy the request for arbitrary list members. The examples refer only to a separate test database. Do not hardcode its values or example answers. Return one complete fenced sql query.'),dict(role='user',content=json.dumps(context))],temperature=0,top_p=1,max_tokens=768,chat_template_kwargs=dict(enable_thinking=False))
                    body=query(payload,8017,cache,client)[1]['sql'];calls=1
                child=bind(body,table,key,anchor)
                accepted=not test(body) and execute(db,0,child) is not None
                cy=grade(db,child,ts[-1]['gold'])
                if accepted:y=cy;cov=cov or cy
                obs[arm+'_child']=dict(sql=child,body_slot=k,anchor_slot=k if arm=='private' else a,correct=cy)
            obs[arm]=dict(y=y,cov=cov,calls=calls,accepted=accepted)
        con.close()
        return obs
    with httpx.Client(trust_env=False,timeout=150) as client,concurrent.futures.ThreadPoolExecutor(10) as ex:
        return list(ex.map(case,[v for v in data if v['condition'] in conditions]))
