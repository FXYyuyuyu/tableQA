"""Admit an extra branch on an explicit output check with a fixed row scope."""
import re
from plan540 import BASE, execute
import sys

sys.path.insert(0,str(BASE/'e537_peer_edit_ceiling'))
from edits import display_wording, canonical_words, latest, bound, key, exp

COUNT_CUE=re.compile(r'\b(?:how many|what (?:is|was) the number of|count the number of)\b',re.I)
ROW_SCOPE=('from_','joins','where','group','having','order','limit','offset','distinct')

def verdict(ds,row,original,branch):
    db=row['db']
    if not branch or branch==original or execute(ds,db,branch)[0]!='ok':
        return None
    old,new=bound(ds,db,original),bound(ds,db,branch)
    if old is None or new is None:
        return None
    if any(key(old.args.get(k))!=key(new.args.get(k)) for k in ROW_SCOPE):
        return None
    question=latest(row['q'])[0]
    if COUNT_CUE.search(question):
        correct=lambda tree:len(tree.expressions)==1 and isinstance(tree.expressions[0].unalias(),exp.Count)
        return 'explicit_count' if correct(new) and not correct(old) else None
    req=display_wording(question)
    if req is None:return None
    expected=canonical_words(req[2])
    if not expected:return None
    def fields(tree):
        return {canonical_words(x.unalias().name) for x in tree.expressions if isinstance(x.unalias(),exp.Column) and not x.unalias().is_star}
    before,after=fields(old),fields(new)
    if req[0]=='add' and len(before)==len(old.expressions) and len(after)==len(new.expressions) and expected not in before and after==before|{expected}:
        return 'append_named_field'
    if req[0]=='replace' and len(new.expressions)==1 and after=={expected} and before!=after:
        return 'replace_named_field'
    return None
