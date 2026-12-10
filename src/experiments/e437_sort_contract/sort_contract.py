from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
import json
from pathlib import Path
import re
import sqlite3
import sys

from sqlglot import exp

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e436_display_history'))
import display_history as history

di=history.di
POLITE=r'(?:(?:okay|ok|yes|great|thanks|please|now|then|can you|could you|can we|can i)\b[\s,.:!?]*)*'
OBJECT=r'(?:them|it|these|those|(?:(?:those|these|the|this|that)\s+)?(?:results?|rows?|list|ones|entries|records|items))'
ORDER_PHRASE=r'(?:in\s+(?:(?:an?|the)\s+)?(?:ascending|descending|alphabetical|alphabetic|reverse|chronological)\s+order|sorted\s+by|ordered\s+by)'
REQUEST=re.compile(r'^'+POLITE+r'(?:(?:sort|order|arrange|rank)\s+(?:'+OBJECT+r'\b|by\b)|(?:show|display|list|give)\s+(?:me\s+)?'+OBJECT+r'\s+'+ORDER_PHRASE+r'\b|(?:what|how)\s+about\s+'+ORDER_PHRASE+r'\b)',re.I)
OTHER=re.compile(r'\b(?:show|display|give|return|include|including|remove|add|without|filter|also|with their|as well|top|limit)\b',re.I)


def ordering(question):
    q=question.split('|')[-1].strip()
    match=REQUEST.search(q)
    return bool(match and not OTHER.search(q[match.end():]))


def body(q):
    skeleton=q.select(exp.Literal.number(1),append=False)
    skeleton.set('order',None)
    return skeleton.sql(dialect='sqlite',normalize=True)


def update(question,current,previous,catalog,database):
    if not previous or not ordering(question):
        return current,'ineligible'
    old,now=history.bound(previous,catalog),history.bound(current,catalog)
    if not old or not now:
        return current,'unbound'
    q,fields,names=now
    before=old[2]
    if before==names:
        return current,'already_preserved'
    if any(t.args.get(key) for t in (q,old[0]) for key in ('limit','offset')) or not q.args.get('order'):
        return current,'not_unbounded_sort'
    if any(len(list(t.find_all(exp.Select)))!=1 or t.find(exp.AggFunc) for t in (q,old[0])):
        return current,'not_unbounded_sort'
    if body(q)!=body(old[0]):
        return current,'different_body'
    keys={history.resolve(o.this,fields) for o in q.args['order'].expressions}
    added=set(names)-set(before)
    if None in keys or not added or added-keys or [f for f in names if f in before]!=before:
        return current,'different_fields'
    sql=history.prior.propose(current,q,fields,tuple(before))
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            con.execute('EXPLAIN QUERY PLAN '+sql).fetchall()
    except sqlite3.Error:
        return current,'unavailable'
    return sql,'carried'


def archive(ds,catalog):
    changed=[]
    counts=Counter()
    seen=set()
    with (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as inp:
        for line in inp:
            g=json.loads(line)
            assert g['did'] not in seen
            seen.add(g['did'])
            prev=['']*7
            db=g['db']
            for j,t in enumerate(g['turns']):
                slots=t['arms']['independent']['chains']
                assert len(slots)==7
                for k,c in enumerate(slots):
                    raw=c['pred_sql']
                    sql,why=update(c['question'],raw,prev[k],catalog[db],history.original_db(ds,db))
                    counts[why]+=1
                    if sql!=raw:
                        changed.append(dict(did=g['did'],tid=j,db=db,slot=k,before=raw,after=sql,question=c['question']))
                    prev[k]=sql
    di.write(HERE/f'candidates_{ds}.json',dict(reasons=counts,changes=changed))


def main():
    (HERE/'answers').mkdir(exist_ok=True)
    history.trial.OUT=HERE
    old=history.HERE
    excluded=set(di.read(old/'excluded_databases.json'))
    results=di.read(old/'report.json')
    for ds in ('sparc','cosql'):
        excluded.update(p['db'] for p in di.read(old/f'panel_{ds}.json'))
        excluded.update(r['db'] for r in results[ds]['mirror']['changes'] if len(set(r['ts']))>1)
    di.write(HERE/'excluded_databases.json',sorted(excluded))
    for ds in ('sparc','cosql'):
        catalog=di.catalog(ds)
        history.mirror(ds,update,HERE)
        archive(ds,catalog)
        panel=history.select(ds,excluded,ordering,'e437')
        di.write(HERE/f'panel_{ds}.json',panel)
        metadata={d['db_id']:d for d in di.read(di.ROOT/'data'/ds/'tables.json')}
        jobs=[]
        for r in panel:
            db=r['db']
            intro='SQLite schema:\n'+history.schema(ds,db)[0]+'\nForeign keys: '+history.layout(metadata[db])+'\n'
            jobs.append((ds,r,intro,catalog[db]))
        print(ds,len(panel),len({r['db'] for r in panel}),sum(len(r['qs']) for r in panel),flush=True)
        with ThreadPoolExecutor(24) as pool:
            groups=list(pool.map(partial(history.generate,transform=update,folder=HERE),jobs))
        di.write(HERE/f'transfer_{ds}.json',[r for g in groups for r in g])


if __name__=='__main__':
    main()
