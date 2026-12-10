"""Expand membership to query forms with a verifiable entity grain."""
import sqlite3
import time
from contextlib import closing
from functools import lru_cache

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError

from common479 import ROOT
from constraints479 import MAX_ROWS,checks,primary_key
from e477_components import catalog


def physical_key(ds,db,table,allow_rowid):
    declared=primary_key(ds,db,table)
    if declared or not allow_rowid:
        return declared
    names={x.casefold() for t,columns in catalog(ds,db).items() if t.casefold()==table.casefold() for x in columns}
    return next(((x,) for x in ('rowid','_rowid_','oid') if x not in names),())


def sources(node):
    source=node.args.get('from_') or node.args.get('from')
    if source is None or not isinstance(source.this,exp.Table):
        return None
    tables=[source.this]
    for join in node.args.get('joins',[]):
        if (not isinstance(join.this,exp.Table) or any(join.args.get(k) for k in ('side','method','using'))
                or join.args.get('on') is None):
            return None
        tables.append(join.this)
    if len({t.name.casefold() for t in tables})!=len(tables):
        return None
    return tables


def lookup(ds,db,tables,col):
    name=col.name.casefold()
    source=col.table.casefold()
    catalog_columns=catalog(ds,db)
    names={t.casefold():{c.casefold() for c in cols} for t,cols in catalog_columns.items()}
    matched=[t for t in tables if (not source or t.alias_or_name.casefold()==source)
             and name in names.get(t.name.casefold(),set())]
    return matched[0] if len(matched)==1 else None


@lru_cache(maxsize=4096)
def entity_query(ds,db,sql):
    if not sql:
        return None
    try:
        nodes=parse(sql,read='sqlite')
    except (SqlglotError,ValueError):
        return None
    if len(nodes)!=1 or not isinstance(nodes[0],exp.Select):
        return None
    node=nodes[0]
    if any(node.args.get(x) for x in ('group','having','with','with_','qualify','offset','windows')):
        return None
    tables=sources(node)
    if not tables:
        return None
    expressions=[x.unalias() for x in node.expressions]
    singleton=len(expressions)==1
    is_star=singleton and isinstance(expressions[0],exp.Star)
    count=singleton and isinstance(expressions[0],exp.Count)
    if (is_star or count) and len(tables)==1:
        owner=tables[0]
    elif expressions and all(isinstance(col,exp.Column) for col in expressions):
        owners=[lookup(ds,db,tables,c) for c in expressions]
        if not all(owners) or len({t.alias_or_name.casefold() for t in owners})!=1:
            return None
        owner=owners[0]
    else:
        return None
    dskey=primary_key(ds,db,owner.name)
    pk=physical_key(ds,db,owner.name,allow_rowid=len(tables)==1)
    if not pk:
        return None
    keys={x.casefold() for x in pk}
    if count:
        expression=expressions[0].this
        if (node.args.get('limit') or not (isinstance(expression,exp.Star) or
             isinstance(expression,exp.Column) and expression.name.casefold() in {x.casefold() for x in dskey})):
            return None
    if node.args.get('distinct') and not (is_star and dskey or all(isinstance(c,exp.Column) for c in expressions)
                                           and keys<={c.name.casefold() for c in expressions}):
        return None
    limit=node.args.get('limit')
    if limit:
        order=node.args.get('order')
        if not dskey or len(tables)!=1 or not order or not keys<={o.this.name.casefold() for o in order.expressions
                if isinstance(o.this,exp.Column) and lookup(ds,db,tables,o.this) is owner}:
            return None
        if not all(isinstance(o.this,exp.Column) and lookup(ds,db,tables,o.this) is owner for o in order.expressions):
            return None
    else:
        node.set('order',None)
    node.set('expressions',[exp.column(c,table=owner.alias_or_name,quoted=True) for c in pk])
    return owner.name.casefold(),pk,node.sql(dialect='sqlite')


@lru_cache(maxsize=512)
def rows(ds,db,query):
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as c:
        deadline=time.monotonic()+2
        c.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
        try:
            result=c.execute(query).fetchmany(MAX_ROWS+1)
        except sqlite3.Error:
            return None
    if not result or len(result)>MAX_ROWS or any(x is None for row in result for x in row):
        return None
    return frozenset(tuple((type(x).__name__,repr(x)) for x in row) for row in result)


def extended_checks(ds,db,prior,sql):
    base=checks(ds,db,prior,sql)
    if base['membership']!='unknown':
        return base
    a,b=(entity_query(ds,db,s) for s in (prior,sql))
    if not a or not b or a[:2]!=b[:2]:
        return base
    old,new=(rows(ds,db,x[2]) for x in (a,b))
    if not old or not new:
        return base
    return dict(base,membership='pass' if new<=old else 'fail')
