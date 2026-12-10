"""Compile a grounded follow-up operation over a previously predicted SQLite query."""
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3

from sqlglot import exp, parse, errors

HINT=re.compile(r"\b(their|these|those|them|ones|they|it|its|his|her|that|this|previous|listed|the list|the results?|how many|number of|sort|order by|sorted|descending|ascending|filter|narrow|restrict|what about|how about)\b",re.I)
PLAN_PROMPT="""Translate only the final user turn into an operation on the previous answer's rows, if the question explicitly continues that same population. Previous SQL is a prediction. Check that it captured the constraints in the earlier question(s). If it dropped a needed condition, the new question changes population, adds a join, changes grouping, asks for an extremum or top-k, or any part is ambiguous or unsupported, return {"op":"reset"}. Never silently omit part of a request. Interpret a count as the number of rows only when that is really the unit the user asks to count. For an earlier simple COUNT(*) the source rows can be used if the user asks about those entities. Sorting or filtering an existing list keeps its displayed fields unless new fields are requested. Use only supplied exact table.column names. Return one JSON object: {"op":"rows" or "count","fields":[],"where":null,"order":[]}. For rows use fields=[] to retain the display, otherwise list exactly the requested fields. Optional where is {"field":"table.column","cmp":"eq|ne|gt|ge|lt|le","value":a literal mentioned in the final question}. Order is a list of {"field":"table.column","direction":"asc|desc"}. No extra keys. If constraints cannot be expressed return {"op":"reset"}."""


def trigger(question):
    return bool(HINT.search(question.split('|')[-1]))


@dataclass
class Relation:
    query: exp.Select
    kind: str
    fields: dict


def describe(sql,schema):
    if not sql:
        return None
    try:
        statements=parse(sql,read='sqlite')
    except (errors.SqlglotError,ValueError):
        return None
    if len(statements)!=1 or not isinstance(statements[0],exp.Select):
        return None
    q=statements[0]
    if not q.args.get('from_') or q.args.get('with_') or q.find(exp.Window):
        return None
    refs=[q.args['from_'].this]+[j.this for j in q.args.get('joins',[])]
    if any(not isinstance(t,exp.Table) or t.name.lower() not in schema for t in refs):
        return None
    if len({t.name.casefold() for t in refs})!=len(refs):
        return None
    fields={t.name+'.'+c:(t.alias_or_name,c) for t in refs for c in schema[t.name.lower()]}
    aggs=[n for n in q.find_all(exp.AggFunc) if n.find_ancestor(exp.Select) is q]
    is_count=(len(q.expressions)==1 and isinstance(q.expressions[0],exp.Count) and
              isinstance(q.expressions[0].this,exp.Star))
    if q.args.get('group') or q.args.get('having') or q.args.get('distinct'):
        kind='displayed_rows'
        if aggs and not q.args.get('group'):
            return None
    elif aggs:
        if not is_count or any(q.args.get(k) for k in ('limit','offset','order')):
            return None
        kind='count_source'
    elif all(isinstance(p,(exp.Star,exp.Column)) for p in q.expressions):
        kind='source_rows'
    else:
        return None
    return Relation(q,kind,fields)


def literal(value,question):
    if type(value) not in (int,float,str) or not str(value).strip():
        return None
    if not re.search(r'(?<!\w)'+re.escape(str(value))+r'(?!\w)',question,re.I):
        return None
    return exp.Literal.string(value) if isinstance(value,str) else exp.Literal.number(value)


def compile_plan(rel,packet,question,db):
    if not isinstance(packet,dict):
        return None,'format'
    op=packet.get('op')
    if op=='reset':
        return None,'reset'
    if set(packet)!={'op','fields','where','order'} or op not in ('rows','count'):
        return None,'format'
    fields,where,order=packet['fields'],packet['where'],packet['order']
    if not isinstance(fields,list) or not all(isinstance(f,str) and f in rel.fields for f in fields):
        return None,'field'
    if len(fields)!=len(set(fields)) or not isinstance(order,list) or (op=='count' and (fields or order)):
        return None,'format'
    prior=rel.query
    capped=bool(prior.args.get('limit') or prior.args.get('offset'))
    if rel.kind=='displayed_rows' and (op!='count' or where is not None):
        return None,'grain'
    if rel.kind=='count_source' and (op!='rows' or not fields):
        return None,'grain'
    if capped and (where is not None or order):
        return None,'topk'
    if fields and prior.args.get('order') and any(not isinstance(o.this,exp.Column) for o in prior.args['order'].expressions):
        return None,'ordinal'
    def column(f):
        alias,name=rel.fields[f]
        return exp.column(name,table=alias,quoted=True)
    q=prior.copy()
    if where is not None:
        if not isinstance(where,dict) or set(where)!={'field','cmp','value'}:
            return None,'filter'
        ops=dict(eq=exp.EQ,ne=exp.NEQ,gt=exp.GT,ge=exp.GTE,lt=exp.LT,le=exp.LTE)
        f,cmp=where['field'],where['cmp']
        v=literal(where['value'],question.split('|')[-1])
        if not isinstance(f,str) or f not in rel.fields or not isinstance(cmp,str) or cmp not in ops or v is None:
            return None,'filter'
        q=q.where(ops[cmp](this=column(f),expression=v))
    if op=='count':
        if not capped:
            q.set('order',None)
        if capped or rel.kind=='displayed_rows':
            q=exp.select(exp.Count(this=exp.Star())).from_(q.subquery('previous_rows'))
        else:
            q=q.select(exp.Count(this=exp.Star()),append=False)
    elif fields:
        q=q.select(*(column(f) for f in fields),append=False)
    if order:
        orders=[]
        for o in order:
            if not isinstance(o,dict) or set(o)!={'field','direction'} or not isinstance(o['field'],str) or o['field'] not in rel.fields or o['direction'] not in ('asc','desc'):
                return None,'order'
            desc=o['direction']=='desc'
            orders.append(exp.Ordered(this=column(o['field']),desc=desc,nulls_first=not desc))
        q.set('order',exp.Order(expressions=orders))
    if op=='rows' and where is None and not fields and not order:
        return None,'no_operation'
    sql=q.sql(dialect='sqlite')
    try:
        with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            con.execute('EXPLAIN QUERY PLAN '+sql).fetchall()
    except sqlite3.Error:
        return None,'unavailable'
    return sql,op
