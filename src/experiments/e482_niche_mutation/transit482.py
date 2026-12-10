"""Verify typed follow-up edits against each of two viable preceding interpretations."""
import argparse
import pickle
import re
import sys
from collections import defaultdict
from dataclasses import dataclass

from sqlglot import exp

from common482 import DATASETS, EXPS, HERE
from common479 import last_request
from constraints479 import membership, profile
from e477_components import field_words, key

sys.path.insert(0,str(EXPS/'e481_trajectory_vote'))
import replay481 as replay

ARMS={'base':None,'single_parent':'single','dual_parent':'dual'}
REFERENCE=re.compile(r'\b(?:their|these|those|them|same|previous|above)\b',re.I)
FIELDS=re.compile(r'^(?:(?:what (?:is|are)|show(?: me)?|list|give(?: me)?|display)\s+(?:the\s+)?their\s+([^?.]+)|'
                  r'(?:what (?:is|are)|show(?: me)?|list|give(?: me)?|display)\s+(?:the\s+)?(.+?)\s+of\s+'
                  r'(?:these|those|the same|the previous)\s+[a-z][a-z ]*?)[?.!]*$',re.I)
FIELD_STOP=re.compile(r'\b(?:number|average|count|total|least|most|first|last \d|only|whose|where|with|who|how)\b',re.I)
ADD=re.compile(r'\b(?:of these|of those|among them|among these|among those|only those|restrict (?:it|them)|'
               r'filter (?:it|them)|keep only)\b',re.I)
REPLACE=re.compile(r'\b(?:instead(?: of)?|rather than|change .+ from .+ to)\b',re.I)
RANGE=re.compile(r'\b(at least|at most|more than|greater than|over|less than|fewer than|under|'
                 r'exactly|equal to|at or above|at or below)\s+(-?\d+(?:\.\d+)?)\b',re.I)
OPS={'at least':'gte','at or above':'gte','at most':'lte','at or below':'lte','more than':'gt',
     'greater than':'gt','over':'gt','less than':'lt','fewer than':'lt','under':'lt',
     'exactly':'eq','equal to':'eq'}
ATOM=(exp.EQ,exp.NEQ,exp.GT,exp.GTE,exp.LT,exp.LTE)


@dataclass(frozen=True)
class Intent:
    operation: str
    text: str
    fields: tuple = ()


def intent(q):
    text=last_request(q).strip()
    if REPLACE.search(text):
        return Intent('replace',text)
    hit=FIELDS.match(text)
    if hit:
        phrase=(hit[1] or hit[2]).strip(' ?!.')
        if phrase and not FIELD_STOP.search(phrase):
            fields=tuple(field_words(f) for f in re.split(r'\s*(?:,|\band\b)\s*',phrase) if f)
            if fields:
                return Intent('project',text,fields)
    if ADD.search(text) and re.search(r'\b(?:where|with|who|whose|having|only|at least|more than|less than)\b',text,re.I):
        return Intent('add',text)
    return None


def column_name(node):
    if not isinstance(node,exp.Column) or node.is_star:
        return None
    return field_words(node.name)


def simple_atom(atom):
    return isinstance(atom,ATOM) and isinstance(atom.left,exp.Column) and isinstance(atom.right,exp.Literal)


def contains(text,token):
    return bool(token and re.search(r'(?<!\w)'+re.escape(token.casefold())+r'(?!\w)',text.casefold()))


def licensed(atom,text):
    if not simple_atom(atom):
        return False
    value=atom.right.this
    col=' '.join(column_name(atom.left) or ())
    numeral=not atom.right.is_string
    ranges=[(OPS[x.casefold()],v) for x,v in RANGE.findall(text)]
    if numeral and ranges:
        return (atom.key,value) in ranges
    return contains(text,value) and (contains(text,col) or not numeral) and atom.key=='eq'


def parent_tests(ds,db,parent,current,operation):
    p,c=profile(ds,db,parent),profile(ds,db,current)
    if p is None or c is None or p.entity != c.entity or p.source != c.source:
        return 'unknown'
    pm,cm=membership(ds,db,parent),membership(ds,db,current)
    if pm is None or cm is None or not pm:
        return 'unknown'
    pp,cp={key(x):x for x in p.atoms},{key(x):x for x in c.atoms}
    if operation.operation=='project':
        cols=tuple(column_name(x.unalias()) for x in c.node.expressions)
        if not all(cols):
            return 'unknown'
        if cols!=operation.fields or pm!=cm:
            return 'fail'
        return 'pass' if pp.keys()==cp.keys() else 'unknown'
    added=[cp[k] for k in cp.keys()-pp.keys()]
    removed=[pp[k] for k in pp.keys()-cp.keys()]
    if operation.operation=='add':
        if not cm<=pm or removed:
            return 'fail'
        if added and all(licensed(x,operation.text) for x in added):
            return 'pass'
        return 'unknown'
    if len(added)!=1 or len(removed)!=1 or not all(simple_atom(x) for x in added+removed):
        return 'unknown'
    old,new=removed[0],added[0]
    if key(old.left)!=key(new.left):
        return 'fail'
    # Require an explicit old-value/new-value contrast in the current wording.
    head, marker, tail=re.split(r'\b(instead of|rather than)\b',operation.text,maxsplit=1,flags=re.I) if re.search(
        r'\b(instead of|rather than)\b',operation.text,re.I) else ('','','')
    if marker:
        return ('pass' if contains(tail,old.right.this) and licensed(new,head) else 'unknown')
    change=re.search(r'\bfrom\s+(.+?)\s+to\s+(.+)',operation.text,re.I)
    if change and contains(change[1],old.right.this) and contains(change[2],new.right.this) and old.key==new.key:
        return 'pass'
    return 'unknown'


def frame(ds,row,submitted,mode,system):
    db=row['db']
    buckets=ranked(row,system,nonempty=True)
    if not buckets:
        return None
    db_result=system.exq(submitted,db)
    if not db_result or not db_result['n']:
        return None
    leader=next((g for g in buckets if system.exq(g[0]['sql'],db)['sig']==db_result['sig']),None)
    if leader is None:
        return None
    alternatives=[g for g in buckets if g is not leader]
    if mode=='dual' and not alternatives:
        return None
    parents=[submitted]
    if mode=='dual':
        other=system.stage2(alternatives[0],db,ctx=row.get('ctx'))
        parents.append(other['sql'])
    return parents,ds,True


def ranked(row,system,nonempty):
    seen=defaultdict(list)
    for c in row['cands']:
        observed=system.exq(c['sql'],row['db'])
        if observed and (not nonempty or observed['n']):
            seen[observed['sig']].append(c)
    return sorted(seen.values(),key=lambda g:(-len(g),g[0]['slot']))


def choose(row,default,mode,previous,system,proved):
    if mode is None:
        return default,'base'
    requested=intent(row['q'])
    if requested is None:
        return default,'unknown_intent'
    if not previous:
        return default,f'{requested.operation}_no_anchors'
    if proved:
        return default,f'{requested.operation}_typed_contract'
    parents,ds,_=previous
    buckets=ranked(row,system,nonempty=False)
    if len(buckets)<2 or default not in buckets[0] and len(buckets[0])==len(buckets[1]) and default not in buckets[1]:
        return default,f'{requested.operation}_no_competition'
    best=buckets[0] if default in buckets[0] else buckets[1]
    if default not in best or len(best)!=len(buckets[0]):
        return default,f'{requested.operation}_other_override'
    other=next((g for g in buckets if g is not best),None)
    if other is None or len(best)-len(other)>2:
        return default,f'{requested.operation}_no_competition'
    db=row['db']
    def status(c):
        return [parent_tests(ds,db,p,c['sql'],requested) for p in parents]
    incumbents=[status(c) for c in best]
    challengers=[(c,status(c)) for c in other]
    if all('unknown' in ys and 'pass' not in ys for ys in incumbents+[ys for _,ys in challengers]):
        return default,f'{requested.operation}_unresolved'
    # Retain a plausible incumbent under either parent. Unknown cannot be used
    # as negative evidence. The challenger must complete an explicit edit.
    if not all(all(v=='fail' for v in ys) for ys in incumbents):
        return default,f'{requested.operation}_incumbent_viable'
    verified=[c for c,ys in challengers if 'pass' in ys]
    if not verified:
        return default,f'{requested.operation}_challenger_unverified'
    return system.stage2(verified,db,ctx=row.get('ctx')),f'{requested.operation}_switched'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DATASETS)
    args=p.parse_args(replay.ARGS)
    replay.ARMS=ARMS
    replay.frame=frame
    replay.choose=choose
    replay.HERE=HERE
    # This replay has no trajectory-vote diagnostic. Its exposure is counted by
    # explicit edit type and by the adjudication outcome.
    replay.audit_reliability=lambda *args: {}
    dest=HERE/f'report_{args.ds}.json'
    if dest.exists():
        raise FileExistsError(dest)
    replay.evaluate(args.ds,replay.frozen_system(),pickle.loads((replay.ARCHIVE/'candidate_cache.pkl').read_bytes()))
    dest.replace(HERE/f'transit_{args.ds}.json')
