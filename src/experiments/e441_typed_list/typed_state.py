"""Distinguish counting a list from counting entities in a base table; keep equivalent SQL text."""
from pathlib import Path
import re
import sys
from sqlglot import exp

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'e440_list_memory'),str(HERE.parent/'e438_rowset_generation')]
import list_state as base
from rowset import describe

OTHER_UNIT=re.compile(r'\b(tables?|different|distinct|unique|each|per)\b',re.I)


def canonical(sql,schema):
    rel=describe(sql,schema)
    if not rel or len(list(rel.query.find_all(exp.Select)))!=1:
        return None
    q=rel.query.copy()
    refs=base.binding(q,schema)
    if len(set(refs.values()))!=len(refs):
        return None
    for col in list(q.find_all(exp.Column)):
        key=base.field(col,refs,schema)
        if not key:
            return None
        col.replace(exp.column(key[1],table=key[0],quoted=True))
    for table in q.find_all(exp.Table):
        table.set('this',exp.to_identifier(table.name.casefold(),quoted=True))
        table.set('alias',None)
    return q


def update(question,raw,last,retained,turn,schema,db,persistent):
    current=question.split('|')[-1].strip()
    if base.COUNT.fullmatch(current) and OTHER_UNIT.search(current):
        anchor=base.Memory(raw,turn) if base.list_relation(raw,schema) else None
        return raw,'ordinary',anchor,None
    sql,reason,state,origin=base.update(question,raw,last,retained,turn,schema,db,persistent)
    if sql!=raw and reason!='ordinary':
        first=canonical(raw,schema)
        if first is not None and first==canonical(sql,schema):
            if state and state.turn==turn:
                state=base.Memory(raw,turn)
            return raw,reason,state,origin
    return sql,reason,state,origin
