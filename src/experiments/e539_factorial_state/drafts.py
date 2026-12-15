"""Prepare schema-based R drafts and delexicalized training A drafts."""
from collections import defaultdict
from functools import lru_cache
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from state import exp,parse,SqlglotError,words,question,STOP,AGG,RANK_WORD,LINK

ROOT=Path(__file__).resolve().parents[3]

@lru_cache(maxsize=128)
def schema(ds,db):
    db_file=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    relations={}
    with closing(sqlite3.connect(db_file.as_uri()+'?mode=ro',uri=True)) as con:
        for table, in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
            cols=[(name,kind,pk) for _,name,kind,_,_,pk in con.execute('SELECT * FROM pragma_table_info(?)',(table,))]
            keys=[name for name,_,pk in sorted(cols,key=lambda n:n[2]) if pk]
            links=[f'{src} = {other}.{dst}' for _,_,other,src,dst,*_ in con.execute('SELECT * FROM pragma_foreign_key_list(?)',(table,))]
            relations[table]=dict(columns=[f'{name} {kind}'.strip() for name,kind,_ in cols],primary_key=keys,links=links)
    return relations

def relation_draft(relations,q):
    terms=set(words(q))-STOP
    scored=[]
    for table,info in relations.items():
        field_matches=[col for col in info['columns'] if terms & (set(words(col))-STOP)]
        overlap=terms & set(words(table))
        rank=3*len(overlap)+len(field_matches)
        if rank:
            scored.append((-rank,table,field_matches[:8]))
    return [dict(table=t,matching_columns=fields,primary_key=relations[t]['primary_key'],paths=relations[t]['links'])
            for _,t,fields in sorted(scored)[:4]]

def features(text):
    q=question(text)
    return set(words(q))-STOP

def operation_cues(text):
    q=question(text)
    return tuple(bool(p.search(q)) for p in (AGG,RANK_WORD,LINK))

def template(sql):
    try:
        tree=parse(sql,read='sqlite')[0]
    except (SqlglotError,IndexError):
        return None
    if not isinstance(tree,exp.Select):
        return None
    def delex(node):
        def generic(piece):
            if isinstance(piece,exp.Column):
                return exp.column('FIELD')
            if isinstance(piece,exp.Literal):
                return exp.var('N')
            if isinstance(piece,(exp.Select,exp.Subquery)):
                return exp.var('SUBEXPRESSION')
            return piece
        return node.transform(generic,copy=True).sql(dialect='sqlite')
    return dict(output=[delex(c.unalias()) for c in tree.expressions],
                grouped=bool(tree.args.get('group')),distinct=bool(tree.args.get('distinct')),
                having=bool(tree.args.get('having')),order=delex(tree.args['order']) if tree.args.get('order') else None,
                limit=bool(tree.args.get('limit')))

def training_bank(ds):
    data=json.loads((ROOT/'data'/ds/'train.json').read_text())
    rows=[]
    for dia in data:
        for r in dia['interaction']:
            shape=template(r['query'])
            if shape:
                q=r['utterance']
                rows.append((dia['database_id'],features(q),operation_cues(q),shape))
    return rows

def answer_draft(bank,db,q):
    terms=features(q)
    cues=operation_cues(q)
    hits=[]
    for other,match,pattern,draft in bank:
        if other==db:
            continue
        overlap=len(terms&match)/math.sqrt(max(1,len(terms)*len(match)))
        score=overlap-sum(a!=b for a,b in zip(cues,pattern))
        hits.append((score,draft))
    return max(hits,key=lambda item:item[0])[1] if hits else None
