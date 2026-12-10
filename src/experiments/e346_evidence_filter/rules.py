"""Gold-free evidence proposals. Detection is separate from scoring and adoption."""
import re
import sqlite3
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT=Path(__file__).resolve().parents[3]
NEG=re.compile(r"\b(not|without|never|no|except|excluding)\b|don['’]t|doesn['’]t|didn['’]t|haven['’]t",re.I)
COMPARE=(exp.EQ,exp.NEQ,exp.GT,exp.GTE,exp.LT,exp.LTE)


@lru_cache(None)
def schema_fields(db):
    import json
    merged={}
    for ds in ['sparc','cosql']:
        merged.update({t['db_id']:t for t in json.loads((ROOT/f'data/{ds}/tables.json').read_text())})
    t=merged[db];tabs=t['table_names_original'];cols=t['column_names_original']
    fields={name.lower():set() for name in tabs};pks={name.lower():set() for name in tabs}
    for ti,col in cols:
        if ti>=0:fields[tabs[ti].lower()].add(col.lower())
    for idx in t['primary_keys']:
        for j in idx if isinstance(idx,list) else [idx]:
            ti,col=cols[j];pks[tabs[ti].lower()].add(col.lower())
    fk=[]
    for child,parent in t['foreign_keys']:
        a,c=cols[child];b,p=cols[parent];fk.append((tabs[a].lower(),c.lower(),tabs[b].lower(),p.lower()))
    return fields,pks,fk


def parse(sql):
    try:return sqlglot.parse_one(sql,read='sqlite') if sql else None
    except sqlglot.errors.SqlglotError:return None


def execute(sql,db,cap=20001):
    con=sqlite3.connect(f'file:{ROOT}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True)
    con.text_factory=lambda b:b.decode(errors='ignore')
    start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>2),10000)
    try:
        cur=con.execute(sql);rows=cur.fetchmany(cap)
        return None if len(rows)>=cap else rows
    except sqlite3.Error:return None
    finally:con.close()


def text_year(tree,context):
    new=tree.copy();hits=[]
    for node in new.walk():
        if not isinstance(node,COMPARE):continue
        for fn,lit in [(node.left,node.right),(node.right,node.left)]:
            if not isinstance(lit,exp.Literal) or lit.is_string:continue
            if not re.fullmatch(r'[1-9][0-9]{3}',str(lit.this)):continue
            if not re.search(r'(?<!\d)'+re.escape(str(lit.this))+r'(?!\d)',context):continue
            f=fn.sql(dialect='sqlite').lower()
            supported=bool(re.match(r"strftime\s*\(\s*'%Y'".lower(),f) or re.match(r'substr\s*\(.*?,\s*1,\s*4\s*\)$',f))
            if supported:
                hits.append(dict(expression=fn.sql(dialect='sqlite'),year=lit.this,operator=type(node).__name__))
                lit.replace(exp.Literal.string(str(lit.this)))
    return (new.sql(dialect='sqlite'),hits) if hits else None


def null_poison(tree,q,db):
    if not NEG.search(q):return None
    new=tree.copy();hits=[]
    for node in list(new.find_all(exp.Not)):
        anti=node.this
        if not isinstance(anti,exp.In) or not isinstance(anti.this,exp.Column):continue
        where=node.find_ancestor(exp.Where)
        if where is None:continue
        parent=node.parent;allowed=True
        while parent is not where:
            if parent is None or not isinstance(parent,(exp.And,exp.Paren)):allowed=False;break
            parent=parent.parent
        if not allowed:continue
        sub=anti.args.get('query')
        select=sub.this if isinstance(sub,exp.Subquery) else sub
        if not isinstance(select,exp.Select) or len(select.expressions)!=1 or not isinstance(select.expressions[0],exp.Column):continue
        rows=execute(select.sql(dialect='sqlite'),db)
        if rows is None or not any(r[0] is None for r in rows):continue
        col=select.expressions[0]
        old=select.args.get('where')
        notnull=exp.Not(this=exp.Is(this=col.copy(),expression=exp.Null()))
        select.set('where',exp.Where(this=exp.and_(old.this.copy(),notnull) if old else notnull))
        hits.append(dict(column=col.sql(),subquery_rows=len(rows),null_rows=sum(r[0] is None for r in rows)))
    return (new.sql(dialect='sqlite'),hits) if hits else None


def shadowed_fk(tree,q,db):
    if not NEG.search(q):return None
    fields,pks,fks=schema_fields(db)
    new=tree.copy();hits=[]
    for neg in list(new.find_all(exp.Not)):
        anti=neg.this
        if not isinstance(anti,exp.In) or not isinstance(anti.this,exp.Column):continue
        sub=anti.args.get('query');sub=sub.this if isinstance(sub,exp.Subquery) else sub
        if not isinstance(sub,exp.Select) or len(sub.expressions)!=1:continue
        col=sub.expressions[0]
        if not isinstance(col,exp.Column) or col.table:continue
        inner={t.alias_or_name.lower():t.name.lower() for t in sub.find_all(exp.Table) if t.find_ancestor(exp.Select) is sub}
        if not inner or any(col.name.lower() in fields.get(tab,set()) for tab in inner.values()):continue
        outer=anti.find_ancestor(exp.Select)
        if outer is None:continue
        outside={t.alias_or_name.lower():t.name.lower() for t in outer.find_all(exp.Table) if t.find_ancestor(exp.Select) is outer}
        left=anti.this
        possible=[a for a,t in outside.items() if col.name.lower() in fields.get(t,set())]
        if len(possible)!=1 or left.name.lower()!=col.name.lower():continue
        owner=possible[0]
        if left.table and left.table.lower()!=owner:continue
        target=outside[owner]
        if left.name.lower() not in pks.get(target,set()):continue
        choices=[(alias,c) for alias,tab in inner.items() for child,c,parent,p in fks
                 if child==tab and parent==target and p==left.name.lower()]
        if len(set(choices))!=1:continue
        alias,correct=choices[0]
        sub.set('expressions',[exp.column(correct,table=alias)])
        hits.append(dict(shadowed_projection=col.sql(),actually_binds_to=f'{owner}.{left.name}',
                         declared_fk=f'{alias}.{correct}',target_key=f'{target}.{left.name}'))
    return (new.sql(dialect='sqlite'),hits) if hits else None


def substring(tree,q,tid):
    if tid!=0:return None
    pattern=r"\b(?:contains?|containing)\s+(?:(?:the\s+)?(?:letter|string|word|substring|text)\s+)?['\"]([^'\"]+)['\"]"
    values=re.findall(pattern,q,re.I)
    if len(values)!=1 or not re.fullmatch(r'[A-Za-z0-9 ]+',values[0]):return None
    value=values[0];new=tree.copy();hits=[]
    for node in list(new.walk()):
        if not isinstance(node,(exp.EQ,exp.Like)):continue
        if not isinstance(node.left,exp.Column) or not isinstance(node.right,exp.Literal) or not node.right.is_string:continue
        if node.right.this.casefold()!=value.casefold():continue
        hits.append(dict(column=node.left.sql(),literal=node.right.this))
        node.replace(exp.Like(this=node.left.copy(),expression=exp.Literal.string('%'+node.right.this+'%')))
    return (new.sql(dialect='sqlite'),hits) if hits else None


SORTWORDS=set('please can could would you sort order arrange show list put return them those these it the that this result results ones in by on according to ascending descending asc desc alphabetical alphabetically from a z name names of and their me now okay ok thanks thank great awesome'.split())
NEWFILTER=re.compile(r'\b(where|only|with|without|before|after|more|less|between|than|over|under|instead|except|other|at least|at most)\b|\d',re.I)


def sort_scope(tree,q,prev_sql,previous_context):
    if not re.search(r'\b(sort|order|arrange|ascending|descending|alphabetical|alphabetically)\b',q,re.I) or NEWFILTER.search(q):return None
    prev=parse(prev_sql)
    if not isinstance(tree,exp.Select) or not isinstance(prev,exp.Select):return None
    if tree.args.get('where') or not prev.args.get('where') or not tree.args.get('order'):return None
    if sum(1 for _ in tree.find_all(exp.Select))!=1 or sum(1 for _ in prev.find_all(exp.Select))!=1:return None
    identifiers={w for c in tree.args['order'].find_all(exp.Column) for w in re.findall('[a-z]+',c.name.lower())}
    if set(re.findall('[a-z]+',q.lower()))-(SORTWORDS|identifiers):return None
    a=tree.copy();b=prev.copy()
    for x in [a,b]:x.set('where',None);x.set('order',None)
    if a.sql(dialect='sqlite',normalize=True)!=b.sql(dialect='sqlite',normalize=True):return None
    # A lost hallucinated value should not be copied back merely because it is old.
    for lit in prev.args['where'].find_all(exp.Literal):
        if str(lit.this).lower() not in previous_context.lower():return None
    new=tree.copy();new.set('where',prev.args['where'].copy())
    return new.sql(dialect='sqlite'),[dict(restored_where=prev.args['where'].sql())]


def literal_swap(tree,q,db,prev_sql,history):
    """A strict 'what/how about X' update that accidentally copied the old query."""
    if not re.match(r"^\s*(?:(?:and|also)[, ]+)?(?:(?:what|how)\s+about|(?:and|also)\s+for|same\s+for)\b",q,re.I):return None
    prev=parse(prev_sql)
    if not isinstance(prev,exp.Select) or not isinstance(tree,exp.Select):return None
    if sum(1 for _ in tree.find_all(exp.Select))!=1 or sum(1 for _ in prev.find_all(exp.Select))!=1:return None
    if tree.sql(dialect='sqlite',normalize=True)!=prev.sql(dialect='sqlite',normalize=True):return None
    where=tree.args.get('where')
    if where is None:return None
    eqs=[x for x in where.find_all(exp.EQ) if isinstance(x.left,exp.Column) and isinstance(x.right,exp.Literal) and x.right.is_string]
    if len(eqs)!=1:return None
    eq=eqs[0];oldvalue=eq.right.this
    if oldvalue.lower() not in ' '.join(history).lower() or oldvalue.lower() in q.lower():return None
    aliases={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
    fields,_,_=schema_fields(db);col=eq.left
    choices=([aliases.get(col.table.lower())] if col.table else [t for t in set(aliases.values()) if col.name.lower() in fields.get(t,set())])
    if len(choices)!=1 or not choices[0]:return None
    table=choices[0];column=col.name
    vals=execute('SELECT DISTINCT "'+column.replace('"','""')+'" FROM "'+table.replace('"','""')+'" WHERE "'+column.replace('"','""')+'" IS NOT NULL LIMIT 5001',db,5001)
    if vals is None:return None
    prefix=set('what how about and also for same the in with one ones please'.split())
    identifiers=set(re.findall('[a-z]+',column.lower()))
    candidates=[]
    for (value,) in vals:
        if not isinstance(value,str) or len(value.strip())<2 or value.casefold()==oldvalue.casefold():continue
        words=set(re.findall('[a-z]+',value.lower()))
        if not words or words<=prefix:continue
        if not re.search(r'(?<!\w)'+re.escape(value)+r'(?!\w)',q,re.I):continue
        if set(re.findall('[a-z]+',q.lower()))-(prefix|identifiers|words):continue
        candidates.append(value)
    if len(set(candidates))!=1:return None
    new=tree.copy();newwhere=new.args['where']
    target=next(x for x in newwhere.find_all(exp.EQ) if isinstance(x.left,exp.Column) and isinstance(x.right,exp.Literal) and x.right.is_string)
    target.set('expression',exp.Literal.string(candidates[0]))
    return new.sql(dialect='sqlite'),[dict(column=f'{table}.{column}',old=oldvalue,new=candidates[0],unique_current_domain_match=True)]


def propose(sql,db,q,tid,prev_sql='',history=()):
    tree=parse(sql)
    if tree is None:return {}
    out={};context=' '.join(list(history)+[q])
    candidates=dict(text_year=text_year(tree,context),null_poison=null_poison(tree,q,db),shadowed_fk=shadowed_fk(tree,q,db),
                    substring=substring(tree,q,tid),sort_scope=sort_scope(tree,q,prev_sql,' '.join(history)) if tid>0 else None)
    candidates['literal_swap']=literal_swap(tree,q,db,prev_sql,history) if tid>0 else None
    # Same observable current DB for all families; no gold/correctness input.
    raw=None
    for family,item in candidates.items():
        if not item:continue
        new,evidence=item
        if raw is None:raw=execute(sql,db)
        after=execute(new,db)
        if raw is None or after is None:continue
        def bag(rows):return Counter(tuple(map(repr,row)) for row in rows)
        if bag(raw)==bag(after):continue
        out[family]=dict(sql=new,evidence=evidence,before_rows=len(raw),after_rows=len(after))
    return out
