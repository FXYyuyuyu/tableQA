from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import re, sqlite3,time
from sqlglot import exp,parse,errors

def select(text):
    try:
        items=parse(text.strip().rstrip(';'),read='sqlite')
    except (ValueError,errors.SqlglotError):return None
    return items[0] if len(items)==1 and isinstance(items[0],exp.Query) else None

def fields(text):
    result={}
    for line in text.splitlines():
        m=re.match(r'^\s*(BASE|A|B):\s*(.+)',line,re.I)
        if m:result[m[1].upper()]=m[2].strip()
    return result

def compose(base,projection):
    if not isinstance(base,exp.Select):return None
    if not projection.strip():return None
    head=select(projection if re.match(r'^\s*select\b',projection,re.I) else 'SELECT '+projection)
    if not isinstance(head,exp.Select) or any(v for k,v in head.args.items() if k not in ('distinct','expressions')):return None
    out=base.copy()
    out.set('expressions',[c.copy() for c in head.expressions])
    out.set('distinct',head.args['distinct'].copy() if head.args.get('distinct') else None)
    return out.sql(dialect='sqlite')

@lru_cache(30000)
def execute(database,sql):
    if not sql or select(sql) is None:return None
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)) as con:
        con.text_factory=lambda b:b.decode(errors='replace')
        deadline=time.monotonic()+4
        con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
        try:
            cur=con.execute(sql);rows=cur.fetchmany(20001)
            if cur.description is None or len(rows)>20000:return None
            cols=tuple(c[0].lower() for c in cur.description)
            bag=tuple(sorted(tuple((type(x).__name__,str(x)) for x in r) for r in rows))
            return (len(cols),bag,cols if not rows else ())
        except (sqlite3.Error,OverflowError):return None

def decode(answer,flat,database):
    part=fields(answer);base=select(part.get('BASE',''))
    choices=[]
    for i,key in enumerate(('A','B')):
        raw=part.get(key,'')
        sql=raw if flat else compose(base,raw)
        if sql and execute(database,sql) is not None:choices.append((i,sql))
    fallback=False
    if not choices and not flat and base is not None:
        sql=base.sql(dialect='sqlite')
        if execute(database,sql) is not None:choices=[(0,sql)];fallback=True
    parent=(base.sql(dialect='sqlite') if not flat and base is not None and execute(database,base.sql(dialect='sqlite')) is not None else
            (choices[0][1] if choices else ''))
    return parent,choices,fallback

def choose(candidates,database,rotation):
    ranked=sorted(candidates,key=lambda c:(c[0]-rotation)%4)
    groups=defaultdict(set)
    for slot,sql in ranked:groups[execute(database,sql)].add(slot//2)
    if not ranked:return ''
    strength=max(map(len,groups.values()))
    return next(sql for _,sql in ranked if len(groups[execute(database,sql)])==strength)
