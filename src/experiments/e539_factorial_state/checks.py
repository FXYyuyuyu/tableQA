"""Candidate-neutral checks for explicitly requested display additions."""
import sys
from pathlib import Path

from state import parse, exp, SqlglotError, question, ADD
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e537_peer_edit_ceiling'))
from edits import display_wording,canonical_words

def output_fields(sql):
    try:
        result=parse(sql,read='sqlite')
    except SqlglotError:
        return None
    if len(result)!=1 or not isinstance(result[0],exp.Select):
        return None
    columns=[e.unalias() for e in result[0].expressions]
    if not all(isinstance(c,exp.Column) and not c.is_star for c in columns):
        return None
    return {canonical_words(c.name) for c in columns}

def choose(row,fallback):
    current=question(row['q'])
    phrasing=display_wording(current) if ADD.search(current) else None
    if phrasing is None or phrasing[0]!='add':
        return fallback
    new_field=canonical_words(phrasing[2])
    base_field=output_fields(fallback['sql'])
    if not new_field or not base_field or new_field in base_field:
        return fallback
    candidates={}
    for cand in row['cands']:
        fields=output_fields(cand['sql'])
        if fields==base_field|{new_field}:
            candidates.setdefault(cand['sql'],cand)
    return next(iter(candidates.values())) if len(candidates)==1 else fallback
