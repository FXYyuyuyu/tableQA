"""Normalize draft strings independently of the SQL that their author submits."""
from functools import lru_cache
import json
import re
from contextlib import closing
import sqlite3

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify
from e477_components import catalog,key,ROOT,execute

LABELS={'rel':'REL','ops':'DRAFT_OPS','req':'REQ'}
REL=('object','keys','from','where')
OPS=('object','select','group','having','order','limit')
BLANK={'','none','null'}
ACTION={'KEEP','ADD','REPLACE','REMOVE','RESET'}


def draft(raw,kind,role,tid):
    visible=raw.rsplit('</think>',1)[-1]
    before=list(re.finditer(r'^\s*SQL\s*:',visible,re.I|re.M))
    end=before[-1].start() if before else len(visible)
    pattern=re.compile(r'^\s*'+LABELS[kind]+r'\s*:\s*(\{[^\n]+\})\s*$',re.I|re.M)
    hits=list(pattern.finditer(visible[:end]))
    source='labelled_json' if hits else None
    if not hits:
        hits=list(re.finditer(r'^\s*(\{[^\n]+\})\s*$',visible[:end],re.M))
        source='bare_json' if hits else None
    item={}
    if hits:
        try:
            result=json.loads(hits[-1].group(1))
            signatures={'rel':('object','keys','where'),'ops':('object','select','group'),
                        'req':('object','request','select')}
            if isinstance(result,dict) and (source=='labelled_json' or set(signatures[kind])<=result.keys()):
                item=result
        except json.JSONDecodeError:
            pass
    values={}
    for field in set((*REL,*OPS,'request')):
        value=item.get(field)
        if field=='keys' and isinstance(value,list):
            values[field]=[v.strip() for v in value[:4] if isinstance(v,str) and v.strip() not in ('?','')]
        elif field in ('select','group','order') and isinstance(value,list) and all(
                isinstance(v,str) for v in value):
            values[field]=', '.join(value)
        elif isinstance(value,(str,int)) and not isinstance(value,bool):
            values[field]=str(value).strip()
    if not item and kind=='req':
        phrasing=re.search(r'^\s*SELF-CONTAINED\s*:\s*([^\n]+)',visible[:end],re.I|re.M)
        if phrasing:
            values['request']=phrasing.group(1).strip()
            source='native_rewrite'
    change=str(item.get('change','')).upper()
    values.update(role=role,kind=kind,turn=tid,parsed=bool(item),
                  before_sql=bool(before and (item or values.get('request'))),source_format=source,
                  change=change if change in ACTION else 'UNKNOWN')
    values['unknown']=[k for k in (REL if kind=='rel' else OPS if kind=='ops' else (*REL,*OPS))
                       if k not in values or values[k]=='?']
    identifiers=re.compile(r'\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b')
    values['dependencies']=sorted({f'{a.casefold()}.{b.casefold()}'
                                  for k,value in values.items() if k in (*REL,*OPS)
                                  for text in ([value] if isinstance(value,str) else value)
                                  for a,b in identifiers.findall(text)})
    return values


def part(unit,name,optional=False):
    val=unit.get(name)
    if not isinstance(val,str) or val=='?':
        return None
    return '' if optional and val.casefold() in BLANK else val


def strip_start(value,head):
    return re.sub(r'^'+head+r'\s+','',value,flags=re.I)


def base(unit):
    src=part(unit,'from')
    condition=part(unit,'where',True)
    if src is None or condition is None:
        return None
    if not src or re.match(r'^(?:INNER |LEFT |CROSS )?JOIN\b',src,re.I):
        table=declared_object(unit)
        if not table:
            return None
        src=table+' '+src if src else table
    return 'FROM '+strip_start(src,'FROM')+(' WHERE '+strip_start(condition,'WHERE') if condition else '')


def operate(unit):
    select=part(unit,'select')
    clauses=[(key,part(unit,key,True)) for key in ('group','having','order','limit')]
    if not select or any(v is None for _,v in clauses):
        return None
    return strip_start(select,'SELECT'),[(name,val) for name,val in clauses if val]


def build(relation,operation):
    rel,op=base(relation),operate(operation)
    if not rel or not op:
        return None
    names=dict(group='GROUP BY',having='HAVING',order='ORDER BY',limit='LIMIT')
    proj,clauses=op
    return 'SELECT '+proj+' '+rel+''.join(' '+names[k]+' '+strip_start(v,names[k]) for k,v in clauses)


@lru_cache(maxsize=12000)
def parsed(ds,db,sql):
    if not sql:
        return None
    try:
        statements=parse(sql,read='sqlite')
        if len(statements)!=1 or not isinstance(statements[0],exp.Select):
            return None
        tree=statements[0]
        if tree.find(exp.Insert,exp.Update,exp.Delete,exp.Create,exp.Command,exp.Pragma):
            return None
        # Physical root aliases are canonicalized in simple frames. Inside
        # nested scopes preserve qualifier-generated aliases and compare strictly.
        tree=qualify(tree,dialect='sqlite',schema=catalog(ds,db),expand_stars=False,
                     quote_identifiers=False,identify=False,validate_qualify_columns=True)
        sources={t.alias_or_name.casefold():t.name.casefold() for t in tree.find_all(exp.Table)}
        if not tree.find(exp.Subquery,exp.CTE) and len(sources)==len(set(sources.values())):
            for col in tree.find_all(exp.Column):
                if col.table.casefold() in sources:
                    col.set('table',exp.to_identifier(sources[col.table.casefold()]))
            for t in tree.find_all(exp.Table):
                t.set('alias',None)
        return tree
    except (SqlglotError,ValueError,TypeError):
        return None


def terms(expr, operator):
    if isinstance(expr,operator):
        return sorted(terms(expr.left,operator)+terms(expr.right,operator))
    if isinstance(expr,exp.Paren):
        return terms(expr.this,operator)
    return [key(expr)]


def relation_parts(tree):
    if tree is None:
        return None
    where=tree.args.get('where')
    filters=tuple(terms(where.this,exp.And)) if where else ()
    from_=key(tree.args.get('from_'))
    joins=key(tree.args.get('joins'))
    return from_,joins,filters,key(tree.args.get('with_'))


def operation_parts(tree):
    if tree is None:
        return None
    return (tuple(key(e.unalias()) for e in tree.expressions), key(tree.args.get('distinct')),
            tuple(sorted(key(e) for e in tree.args['group'].expressions)) if tree.args.get('group') else (),
            *(key(tree.args.get(k)) for k in ('having','order','limit','offset')))


def outer_tables(tree):
    roots=[]
    frm=tree.args.get('from_')
    if frm:
        roots.append(frm.this)
    roots.extend(j.this for j in tree.args.get('joins',()))
    return {t.name.casefold() for t in roots if isinstance(t,exp.Table)}


@lru_cache(maxsize=512)
def keys_for(ds,db,table):
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        return tuple(f'{table}.{v.casefold()}' for v,_ in con.execute(
            'SELECT name,pk FROM pragma_table_info(?) WHERE pk>0 ORDER BY pk',(table,)))


def declared_object(unit):
    value=part(unit,'object')
    return value.casefold().strip('`"') if value and re.fullmatch(r'[`"\w]+',value) else ''


def normalized_keys(unit):
    table=declared_object(unit)
    keys=tuple(v.casefold().replace('"','').replace('`','') for v in unit.get('keys',()))
    return tuple(k if '.' in k else f'{table}.{k}' for k in keys)


def interface(ds,db,rel,ops,require_key=True):
    """Allow an explicit, matched physical entity with a declared database key."""
    a,b=declared_object(rel),declared_object(ops)
    if not a or a!=b:
        return None
    expected=keys_for(ds,db,a)
    stated=normalized_keys(rel)
    if require_key and (not expected or stated!=expected):
        return None
    sql=build(rel,ops)
    tree=parsed(ds,db,sql)
    if tree is None or a not in outer_tables(tree):
        return None
    if execute(ds,db,sql)[0] not in ('ok','empty'):
        return None
    return sql


def rel_tree(ds,db,unit):
    frm=base(unit)
    return parsed(ds,db,'SELECT * '+frm) if frm else None


def op_on_reference(ds,db,unit,reference):
    """Compare an operation draft on the reference population, never for routing."""
    if reference is None:
        return None
    attrs={k:reference.args.get(k) for k in ('from_','joins','where','with_')}
    base=exp.Select(expressions=[exp.Star()])
    for name,v in attrs.items():
        if v is not None:
            base.set(name,[i.copy() for i in v] if isinstance(v,list) else v.copy())
    op=operate(unit)
    if op is None:
        return None
    proj,parts=op
    names=dict(group='GROUP BY',having='HAVING',order='ORDER BY',limit='LIMIT')
    sql=base.sql(dialect='sqlite').replace('SELECT * ','SELECT '+proj+' ',1)
    sql+=''.join(' '+names[k]+' '+strip_start(v,names[k]) for k,v in parts)
    return parsed(ds,db,sql)
