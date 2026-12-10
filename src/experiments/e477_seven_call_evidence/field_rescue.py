"""Select a named output field while checking that the entity rows remain identical."""
import sqlite3
import time
from collections import Counter
from contextlib import closing
from functools import lru_cache

from sqlglot import exp

from e477_common import ROOT, execute
from e477_components import bound,key,predicates,requested_fields
from fields import terms
from probes import generator


def direct_fields(node):
    if node is None:
        return None
    if node.args.get('distinct') or any(node.args.get(k) for k in ('order','limit','offset','group','having')):
        return None
    cols=[c.unalias() for c in node.expressions]
    return cols if all(isinstance(c,exp.Column) for c in cols) else None


@lru_cache(maxsize=1024)
def primary_key(ds,db,table):
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        cols=list(con.execute('SELECT name,pk FROM pragma_table_info(?)',(table,)))
        declared=tuple(name for name,pk in sorted(cols,key=lambda c:c[1]) if pk)
        names={name.casefold() for name,_ in cols}
        return declared or tuple(next(([alias] for alias in ('rowid','_rowid_','oid') if alias not in names),[]))


def row_keys(node,table,cols):
    node=node.copy()
    node.set('expressions',[exp.column(col,table=table,quoted=True) for col in cols])
    return node.sql(dialect='sqlite')


def observed(con,sql):
    deadline=time.monotonic()+1
    con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
    cur=con.execute(sql)
    rows=cur.fetchmany(10001)
    return Counter(tuple(map(repr,r)) for r in rows) if len(rows)<=10000 else None


@lru_cache(maxsize=512)
def preserved_rows(ds,db,left,right):
    a,b=bound(ds,db,left),bound(ds,db,right)
    if not a or not b or sorted(map(key,predicates(a)))!=sorted(map(key,predicates(b))):
        return False
    at={t.name.casefold() for t in a.find_all(exp.Table)}
    bt={t.name.casefold() for t in b.find_all(exp.Table)}
    if not at <= bt:
        return False
    key_tables={c.table.casefold() for p in predicates(a) for c in p.find_all(exp.Column)}
    if len(key_tables)==1 and key_tables<=at:
        table=next(iter(key_tables))
    elif len(at)==1:
        table=next(iter(at))
    else:
        return False
    cols=primary_key(ds,db,table)
    if not cols:
        return False
    sqls=[row_keys(n,table,cols) for n in (a,b)]
    if sqls[0]==sqls[1]:
        return True
    database=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            base,other=(observed(con,s) for s in sqls)
            if not base or base!=other:
                return False
        gen=generator()
        literals=gen.sql_literals([left,right])
        for k in range(2):
            with closing(gen.build(db,literals,f'e477:projection:{k}')) as con:
                con.execute('PRAGMA query_only=ON')
                base,other=(observed(con,s) for s in sqls)
                if not base or base!=other:
                    return False
    except (sqlite3.Error,KeyError,ValueError,OverflowError):
        return False
    return True


def rescue(ds,row,chosen,system):
    db=row['db']
    requested={frozenset(terms(' '.join(field))) for field in requested_fields(row['q'])}
    if len(requested)!=1 or len(next(iter(requested)))<2:
        return chosen
    required=next(iter(requested))
    current=direct_fields(bound(ds,db,chosen['sql']))
    if not current or required in {frozenset(terms(c.name)) for c in current}:
        return chosen
    options=[]
    for c in row['cands']:
        cols=direct_fields(bound(ds,db,c['sql']))
        if (cols and len(cols)==1 and frozenset(terms(cols[0].name))==required and
                execute(ds,db,c['sql'])[0]=='ok' and preserved_rows(ds,db,chosen['sql'],c['sql'])):
            options.append(c)
    if not options:
        return chosen
    return system.select(dict(row,cands=options),prune=False,use_route=False)
