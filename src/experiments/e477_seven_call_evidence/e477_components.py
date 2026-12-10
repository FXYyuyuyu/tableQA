"""Compare bound SQLite components and transplant only supported fragments."""
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify

from e477_common import ROOT, execute, ranked_groups

PARTS = {'projection': ('expressions','distinct'), 'group': ('group','having'),
         'order': ('order','limit','offset')}


@lru_cache(maxsize=256)
def catalog(ds,db):
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        return {table:{col:'UNKNOWN' for col, in con.execute('SELECT name FROM pragma_table_info(?)',(table,))}
                for table, in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def key(node):
    if isinstance(node,list):
        return tuple(key(n) for n in node)
    return node.sql(dialect='sqlite',normalize=True) if node is not None else ''


@lru_cache(maxsize=2048)
def bound(ds,db,sql):
    if not sql:
        return None
    try:
        nodes=parse(sql,read='sqlite')
        if len(nodes)!=1 or not isinstance(nodes[0],exp.Select):
            return None
        node=nodes[0]
        tables=list(node.find_all(exp.Table))
        if (not tables or len({t.name.casefold() for t in tables})!=len(tables) or
                next(node.find_all(exp.Subquery,exp.CTE,exp.Window),None) is not None):
            return None
        if any(j.args.get('side') or j.args.get('method') or j.args.get('using') for j in node.args.get('joins',[])):
            return None
        node=qualify(node,dialect='sqlite',schema=catalog(ds,db),expand_stars=False,
                     quote_identifiers=False,identify=False,validate_qualify_columns=True)
        mapping={t.alias_or_name.casefold():t.name.casefold() for t in node.find_all(exp.Table)}
        for c in node.find_all(exp.Column):
            if c.table.casefold() not in mapping:
                return None
            c.set('table',exp.to_identifier(mapping[c.table.casefold()]))
        for t in node.find_all(exp.Table):
            t.set('alias',None)
        return node
    except (SqlglotError,ValueError):
        return None


def binding(node):
    return tuple(key(node.args.get(p)) for p in ('from','from_','joins'))


def predicates(node):
    where=node.args.get('where')
    def terms(e):
        if isinstance(e,exp.And):
            return terms(e.left)+terms(e.right)
        return [e]
    return terms(where.this) if where else []


def replace_where(node,items):
    node.set('where',exp.Where(this=exp.and_(*(x.copy() for x in items))) if items else None)


def signature(node):
    return (binding(node),tuple(sorted(map(key,predicates(node)))),
            *(tuple(key(node.args.get(p)) for p in fields) for fields in PARTS.values()))


def transplant(ds,db,recipient,parents,status):
    node=bound(ds,db,recipient)
    if node is None:
        return None
    peers=[p for p in parents if p is not None and binding(p)==binding(node)]
    if len(peers)<5:
        return None
    result=node.copy()
    changes=[]
    vote=Counter(k for p in peers for k in set(map(key,predicates(p))))
    supported={key(x):x for p in peers for x in predicates(p) if vote[key(x)]>=5}
    own=predicates(node)
    def lhs(e):
        if isinstance(e,exp.EQ) and isinstance(e.left,exp.Column) and isinstance(e.right,exp.Literal):
            return key(e.left)
        return None
    conflicts={lhs(x) for x in supported.values() if lhs(x)}
    kept=[x for x in own if key(x) in supported or lhs(x) not in conflicts]
    new=list({key(x):x for x in [*kept,*supported.values()]}.values())
    if set(map(key,new)) != set(map(key,own)):
        replace_where(result,new)
        changes.append('filters')
    for part, fields in PARTS.items():
        votes=defaultdict(list)
        for p in peers:
            votes[tuple(key(p.args.get(k)) for k in fields)].append(p)
        shared=next((v[0] for v in votes.values() if len(v)>=5),None)
        if shared is None or all(key(shared.args.get(k))==key(node.args.get(k)) for k in fields):
            continue
        # Preserve the recipient's output interpretation unless its projection has an invalid binding.
        if part=='projection':
            continue
        for k in fields:
            val=shared.args.get(k)
            result.set(k,[v.copy() for v in val] if isinstance(val,list) else val.copy() if val is not None else None)
        changes.append(part)
    if not changes or any(signature(result)==signature(p) for p in peers):
        return None
    child=result.sql(dialect='sqlite')
    mode,sig,_=execute(ds,db,child)
    if mode!='ok' or sig==status[1]:
        return None
    return child,changes


def plan(ds,db,corrected):
    status=[execute(ds,db,s) for s in corrected]
    groups=ranked_groups(ds,db,corrected,range(7))
    if not groups or len(groups[0])<3 or status[groups[0][0]][0]!='ok':
        return {}
    lead=groups[0]
    sizes=[len(g) for g in groups]
    supported=next((g for g in groups[1:] if len(g)>=2 and status[g[0]][0]=='ok'),None)
    membership={k:len(g) for g in groups for k in g}
    proposals={}
    donors=[bound(ds,db,sql) if status[k][0]=='ok' else None for k,sql in enumerate(corrected)]
    for k,sql in enumerate(corrected):
        validity=status[k][0]
        weak=validity=='error' or (validity=='empty' and membership[k]==1) or (
            validity=='ok' and membership[k]==1 and len(lead)>=4)
        if weak:
            hit=transplant(ds,db,sql,donors,status[k])
            if hit:
                proposals[k]={'op':'component','sql':hit[0],'parts':hit[1]}
    effective=sum(sizes)**2/sum(v*v for v in sizes)
    if sum(sizes)>=5 and effective<=1.8 and len(lead)>=4:
        copies=Counter(corrected[k] for k in lead)
        slot=max(lead,key=lambda k:(copies[corrected[k]]>1,k))
        if supported:
            proposals[slot]={'op':'runner','sql':corrected[supported[0]],'effective':effective}
        elif len(groups)==1:
            proposals[slot]={'op':'m3','effective':effective}
    return proposals


def population(ds,db,sql):
    node=bound(ds,db,sql)
    if node is None or node.args.get('distinct') or any(node.args.get(k) for k in ('order','limit','offset','group','having')):
        return None
    if next(node.find_all(exp.AggFunc),None) is not None or not all(isinstance(col.unalias(),exp.Column) for col in node.expressions):
        return None
    return binding(node),tuple(sorted(map(key,predicates(node))))


def field_words(text):
    return tuple(re.findall(r'[a-z0-9]+',text.casefold().replace('_',' ')))


def requested_fields(question):
    match=re.match(r'^(?:please\s+)?(?:show(?: me)?|list|give(?: me)?|display|provide(?: me)?|what (?:are|is))\s+(?:the\s+)?(.+?)(?:\s+(?:of|for|from|where|with)\s+|[?!.]|$)',question.strip(),re.I)
    return tuple(field_words(s.strip()) for s in re.split(r',|\band\b',match[1])) if match else ()


def projection(ds,db,sql):
    q=bound(ds,db,sql)
    return tuple(field_words(c.unalias().name) for c in q.expressions) if q is not None else ()
