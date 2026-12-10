from contextlib import closing
from functools import lru_cache
import re
import sqlite3
from sqlglot import exp,parse,errors

DEM=r'\b(?:those|these|such|the same|the listed)\s+'
PICK="""Given the user questions, a previous predicted query and two current query readings, choose whether the current words explicitly ask for members of the previously displayed VALUES (including other entities with one of those values), or refer only to the previously filtered rows. If a further condition is missing or the choice is ambiguous, select unsure. Return only JSON {"reading":"members|rows|unsure","quote":"contiguous excerpt from the final question referring to that field"}. No SQL."""


def forms(word):
    if word.endswith(('s','sh','ch','x','z')):
        return {word,word+'es'}
    if word.endswith('y') and len(word)>1 and word[-2] not in 'aeiou':
        return {word,word[:-1]+'ies'}
    return {word,word+'s'}


def vocabulary(meta):
    by_table={}
    for (idx,col),(_,name) in zip(meta['column_names_original'],meta['column_names']):
        if idx<0:
            continue
        t=meta['table_names_original'][idx].lower()
        words=set()
        for alias in (col,name):
            tokens=re.findall(r'[a-z0-9]+',alias.lower())
            if tokens:
                words.update(' '.join([*tokens[:-1],end]) for end in forms(tokens[-1]))
        by_table[t,col.lower()]=tuple(sorted(words,key=lambda s:(-len(s),s)))
    return by_table


@lru_cache(16000)
def phrase(patterns):
    return re.compile(DEM+'(?:'+'|'.join(map(re.escape,patterns))+r')\b',re.I)


def matches(q,vocab):
    if not re.search(DEM,q,re.I):
        return {}
    return {f:m.group() for f,terms in vocab.items() if (m:=phrase(terms).search(q))}


def query(sql):
    try:
        parsed=parse(sql,read='sqlite') if sql else []
    except (errors.SqlglotError,ValueError):
        return None
    if len(parsed)!=1 or not isinstance(parsed[0],exp.Select):
        return None
    root=parsed[0]
    if not root.args.get('where') or any(root.args.get(k) for k in ('with_','joins','group','having','qualify','offset')):
        return None
    src=root.args.get('from_')
    if not src or not isinstance(src.this,exp.Table) or src.this.db or src.this.catalog:
        return None
    if len(list(root.find_all(exp.Select)))!=1 or root.find(exp.AggFunc,exp.Window):
        return None
    if not all(isinstance(e,(exp.Star,exp.Column)) for e in root.expressions):
        return None
    return root,src.this


def proposal(old,raw,grounded,vocab,database):
    if not grounded:
        return None
    a,b=query(old),query(raw)
    if not a or not b:
        return None
    prior,old_table=a
    curr,new_table=b
    tbl=old_table.name.lower()
    if tbl!=new_table.name.lower() or len(prior.expressions)!=1:
        return None
    key=prior.expressions[0]
    if not isinstance(key,exp.Column) or key.is_star or (tbl,key.name.lower()) not in grounded:
        return None
    if key.table and key.table.lower()!=old_table.alias_or_name.lower():
        return None
    if len(curr.expressions)==1 and isinstance(curr.expressions[0],exp.Column) and curr.expressions[0].name.lower()==key.name.lower():
        return None
    def where(tree,table):
        pred=tree.args['where'].copy()
        for c in list(pred.find_all(exp.Column)):
            if (c.table and c.table.lower()!=table.alias_or_name.lower()) or (tbl,c.name.lower()) not in vocab:
                return None
            c.replace(exp.column(c.name.lower(),table=tbl,quoted=True))
        return pred
    left,right=where(prior,old_table),where(curr,new_table)
    if left is None or left!=right:
        return None
    alt=curr.copy()
    inner=prior.copy()
    if not inner.args.get('limit'):
        inner.set('order',None)
    field=exp.column(key.name,table=new_table.alias_or_name,quoted=True)
    alt.set('where',exp.Where(this=exp.In(this=field,query=inner.subquery())))
    sql=alt.sql(dialect='sqlite')
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            db.execute('EXPLAIN QUERY PLAN '+sql).fetchall()
    except sqlite3.Error:
        return None
    return dict(proposal=sql,field=tbl+'.'+key.name,phrase=grounded[tbl,key.name.lower()])
