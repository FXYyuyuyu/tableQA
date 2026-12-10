"""Carry the preceding answer fields through an explicit row-only follow-up."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import re
import sqlite3
import sys

from sqlglot import exp

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from field_roles import di, prior, resolve
sys.path.insert(0,str(EXPS/'e420_exclusion_transfer'))
from run_panel import MIRRORS, layout, schema, transcript, trial

ROW_OP=re.compile(r'\b(?:filter(?:ed)?|sort(?:ed)?|order(?:ed)?|narrow(?:ed)?|limit(?:ed)?|restrict(?:ed)?)\b',re.I)
REFERENCE=re.compile(r'\b(these|those|them|they|this|that|ones|it|the list|the results?|the rows?|the entries|previous|above)\b',re.I)
DIRECT=re.compile(r'^(?:(?:ok(?:ay)?|yes|great|thanks|please|now|then|can you|could you|can we|can i|let.s)\b[\s,.?!]*)*(?:filter|sort|order|narrow|limit|restrict)\b',re.I)
FIELD_CHANGE=re.compile(r'\b(?:columns?|fields?|attributes?|instead|as well|along with|together with|additionally|include|including|add|remove|omit|without showing)\b',re.I)


def row_request(q):
    q=q.split('|')[-1].strip()
    return bool(ROW_OP.search(q) and (REFERENCE.search(q) or DIRECT.search(q)) and not FIELD_CHANGE.search(q))


def bound(sql,catalog):
    q=di.simple(sql)
    if q is None:
        return None
    bindings=di.tables(q)
    if not bindings or not all(t in catalog for t in bindings):
        return None
    fields=prior.fields_for(q,catalog)
    names=[resolve(c,fields) for c in q.expressions]
    if not all(names) or len(names)!=len(set(names)):
        return None
    return q,fields,names


def update(question,current,previous,catalog,database):
    if not previous or not row_request(question):
        return current,'ineligible'
    old,now=bound(previous,catalog),bound(current,catalog)
    if not old or not now:
        return current,'unbound'
    if old[2]==now[2]:
        return current,'already_preserved'
    if not all(k in now[1] for k in old[2]):
        return current,'different_source'
    sql=prior.propose(current,now[0],now[1],tuple(old[2]))
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            con.execute('EXPLAIN QUERY PLAN '+sql).fetchall()
    except sqlite3.Error:
        return current,'unavailable'
    return sql,'carried'


def original_db(ds,db):
    return di.ROOT/'data'/ds/'database'/db/(db+'.sqlite')


def mirror(ds,transform=update,folder=HERE):
    catalog=di.catalog(ds)
    source=list(di.rows('train',ds))
    frozen=di.read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    assert len(source)==len(frozen)
    result=[]
    for inp,r in zip(source,frozen):
        did,tid,db=r['did'],r['tid'],r['db']
        assert (did,tid,db)==(inp['did'],inp['tid'],inp['db'])
        if tid:
            assert result[-1]['did']==did and result[-1]['tid']==tid-1
        prev=result[-1]['arms']['history']['sql'] if tid else ''
        sql,reason=transform(inp['q'],r['sql'],prev,catalog[db],original_db(ds,db))
        result.append(dict(did=did,tid=tid,db=db,arms=dict(history=dict(sql=sql,reason=reason))))
    di.write(folder/f'mirror_train_{ds}.json',result)


def select(ds,excluded,trigger=row_request,salt='e436'):
    skip=set(di.read(EXPS/MIRRORS[ds]))
    for folder in ('e420_exclusion_transfer','e422_observed_exclusion/new_panel','e427_previous_result','e428_result_metadata'):
        skip.update(p['did'] for p in di.read(EXPS/folder/f'panel_{ds}.json'))
    for pair in di.read(EXPS/'e415_paired_scope'/f'pairs_{ds}.json'):
        skip.update(d for d,_ in pair['ends'])
    available=[]
    for did,g in enumerate(di.read(di.ROOT/'data'/ds/'train.json')):
        qs=[t['utterance'] for t in g['interaction']]
        db=g['database_id']
        if did not in skip and db not in excluded and any(trigger(q) for q in qs[1:]):
            available.append(dict(did=did,db=db,qs=qs))
    counts=Counter()
    panel=[]
    for r in sorted(available,key=lambda c:hashlib.sha256(f"{salt}|{ds}|{c['did']}".encode()).digest()):
        if counts[r['db']]<4:
            panel.append(r)
            counts[r['db']]+=1
        if len(panel)==100:
            break
    return panel


def generate(job,transform=update,folder=HERE):
    ds,d,header,catalog=job
    did,db,qs=d['did'],d['db'],d['qs']
    previous={'plain':'','history':''}
    result=[]
    for tid,q in enumerate(qs):
        submitted={}
        cache={}
        for arm,prev in previous.items():
            user=header
            if tid:
                user+=transcript(qs[:tid])+'\nPredicted SQL for preceding question:\n'+(prev or '(unavailable)')+'\n'
            user+=f'User {tid+1}: '+q
            if user not in cache:
                name=f'{ds}-{did}-{tid}-{arm}'
                trial.generate((name,trial.PLAIN,user))
                cache[user]=name
            name=cache[user]
            raw=di.read(folder/'answers'/(name+'.json'))['sql']
            sql,reason=transform(q,raw,prev,catalog,original_db(ds,db)) if arm=='history' else (raw,'plain')
            submitted[arm]=dict(sql=sql,raw=raw,reason=reason,request=name)
        result.append(dict(did=did,tid=tid,db=db,q=q,arms=submitted))
        previous={k:v['sql'] for k,v in submitted.items()}
    return result


def main():
    (HERE/'answers').mkdir(exist_ok=True)
    trial.OUT=HERE
    excluded={'customers_card_transactions'}
    for packet in di.read(EXPS/'e434_field_roles/report.json').values():
        for r in packet['changed_cases']:
            if len(set(r['ts'].values()))>1:
                excluded.add(r['db'])
    di.write(HERE/'excluded_databases.json',sorted(excluded))
    for ds in ('sparc','cosql'):
        mirror(ds)
        panel=select(ds,excluded)
        di.write(HERE/f'panel_{ds}.json',panel)
        print(ds,'fresh',len(panel),len({p['db'] for p in panel}),sum(len(p['qs']) for p in panel),flush=True)
        metadata={d['db_id']:d for d in di.read(di.ROOT/'data'/ds/'tables.json')}
        catalog=di.catalog(ds)
        jobs=[]
        for d in panel:
            db=d['db']
            intro='SQLite schema:\n'+schema(ds,db)[0]+'\nForeign keys: '+layout(metadata[db])+'\n'
            jobs.append((ds,d,intro,catalog[db]))
        with ThreadPoolExecutor(24) as pool:
            results=list(pool.map(generate,jobs))
        di.write(HERE/f'transfer_{ds}.json',[r for group in results for r in group])


if __name__=='__main__':
    main()
