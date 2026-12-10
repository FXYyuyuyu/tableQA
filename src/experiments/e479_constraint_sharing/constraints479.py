"""Check a same-entity refinement with SQL predicates and observed membership."""
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache

from sqlglot import exp

from common479 import ROOT
from e477_components import binding, bound, key, predicates, replace_where

MAX_ROWS=20000


@dataclass(frozen=True)
class Profile:
    entity: str
    keys: tuple
    source: tuple
    atoms: tuple
    node: exp.Select


@lru_cache(maxsize=512)
def primary_key(ds,db,table):
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        rows=con.execute('SELECT name FROM pragma_table_info(?) WHERE pk > 0 ORDER BY pk',(table,))
        return tuple(r[0] for r in rows)


@lru_cache(maxsize=2048)
def profile(ds,db,sql):
    node=bound(ds,db,sql)
    if (node is None or node.args.get('distinct') or
            any(node.args.get(k) for k in ('group','having','limit','offset','qualify'))):
        return None
    cols=[x.unalias() for x in node.expressions]
    tables={t.name.casefold() for t in node.find_all(exp.Table)}
    if any(isinstance(c,exp.Star) or (isinstance(c,exp.Column) and c.is_star) for c in cols):
        if len(tables)!=1 or len(cols)!=1:
            return None
        entity=next(iter(tables))
    elif cols and all(isinstance(c,exp.Column) for c in cols) and len({c.table for c in cols})==1:
        entity=cols[0].table.casefold()
    else:
        return None
    pk=primary_key(ds,db,entity)
    if not pk:
        return None
    return Profile(entity,pk,binding(node),tuple(predicates(node)),node)


def key_query(item):
    node=item.node.copy()
    node.set('expressions',[exp.column(c,table=item.entity,quoted=True) for c in item.keys])
    node.set('order',None)
    return node


@lru_cache(maxsize=512)
def membership(ds,db,sql):
    item=profile(ds,db,sql)
    if item is None:
        return None
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        deadline=time.monotonic()+2
        con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
        try:
            rows=con.execute(key_query(item).sql(dialect='sqlite')).fetchmany(MAX_ROWS+1)
        except sqlite3.Error:
            return None
    if len(rows)>MAX_ROWS or any(v is None for r in rows for v in r):
        return None
    return frozenset(tuple((type(v).__name__,repr(v)) for v in r) for r in rows)


def supported_atoms(item):
    """Limit legacy facts to decidable, top-level comparisons against physical columns."""
    result=[]
    for atom in item.atoms:
        if not isinstance(atom,(exp.EQ,exp.NEQ,exp.GT,exp.GTE,exp.LT,exp.LTE)):
            return ()
        if not isinstance(atom.left,exp.Column) or not isinstance(atom.right,exp.Literal):
            return ()
        result.append(atom)
    return tuple(result)


def witnessed(ds,db,item,missing):
    probe=key_query(item)
    criterion=exp.and_(*(x.copy() for x in missing))
    fail=exp.Not(this=exp.Paren(this=exp.Is(this=criterion,expression=exp.true())))
    replace_where(probe,[*item.atoms,fail])
    probe.set('limit',exp.Limit(expression=exp.Literal.number(1)))
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        deadline=time.monotonic()+2
        con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
        try:
            return con.execute(probe.sql(dialect='sqlite')).fetchone() is not None
        except sqlite3.Error:
            return None


@lru_cache(maxsize=4096)
def checks(ds,db,prior_sql,sql):
    prior=profile(ds,db,prior_sql)
    current=profile(ds,db,sql)
    result={'predicate':'unknown','membership':'unknown','missing_predicate':False}
    if prior is None or current is None or prior.entity!=current.entity:
        return result
    old=membership(ds,db,prior_sql)
    new=membership(ds,db,sql)
    if old and new:
        result['membership']='pass' if new<=old else 'fail'
    atoms=supported_atoms(prior)
    if not atoms or prior.source!=current.source or not (old and new):
        return result
    present={key(a) for a in current.atoms}
    missing=[a for a in atoms if key(a) not in present]
    result['missing_predicate']=bool(missing)
    if not missing:
        result['predicate']='pass'
    elif witnessed(ds,db,current,missing):
        result['predicate']='fail'
    return result
