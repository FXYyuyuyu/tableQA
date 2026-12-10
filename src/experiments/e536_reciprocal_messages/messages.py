"""Build question-scoped, verifiable messages from preceding chain nodes."""
import re
import sys
from pathlib import Path

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e531_reconstructed'))
from evidence import execute, fields, request_text, mention, words
from e477_components import bound, predicates
from policy526 import observations as shallow, fingerprint

REFERENCE = re.compile(
    r'\b(?:of (?:these|those|them|it)|among (?:these|those|them)|these|those|them|their|its|'
    r'previous|the same|also|what about|how about|how many of|which of|'
    r'(?:this|that) (?:list|group|one|person|school|customer|student|department|city|table)|'
    r'(?:that|who) (?:is|was|are|were|has|have|had)|and (?:their|the|for)|his|her)\b', re.I)
EDIT = re.compile(r'\b(?:sort|order|filter|narrow|include|remove|exclude|add|keep|only|instead)\b', re.I)
SCOPE_RESET = re.compile(r'\b(?:regardless|across all|ignore|from scratch|start over|no longer)\b', re.I)
RANK = re.compile(r'\b(?:most|fewest|least|first|last|top|highest|lowest|ascending|descending|sort|order|per|each|how many)\b', re.I)
COUNT = re.compile(r'\b(?:how many|count|number of|total|per|each)\b', re.I)
GENERIC = {'id','name','number','code','count','date','type','value','description','text','time'}
COMPARE = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like)

def records(ds, db, sql, last_question):
    status, _, _ = execute(ds, db, sql)
    if status not in ('ok','empty'):
        return []
    try:
        parsed = parse_one(sql, read='sqlite')
    except SqlglotError:
        return []
    if not isinstance(parsed, exp.Select):
        return []
    # Physical field declarations are available even for nested SELECTs. For
    # inheritance, use direct output fields only if the scope is unambiguous.
    declared = fields(ds, db, sql)
    node = bound(ds, db, sql)
    result = []
    if node is not None:
        for alternative in node.expressions:
            col = alternative.unalias()
            if isinstance(col, exp.Column) and not col.is_star:
                result.append(dict(kind='output', table=col.table.lower(), field=col.name.lower()))
        for expr in predicates(node):
            if not isinstance(expr,COMPARE) or not isinstance(expr.left,exp.Column) or not isinstance(expr.right,exp.Literal):
                continue
            if len(words(expr.right.this)) >= 2 and mention(last_question,expr.right.this):
                result.append(dict(kind='explicit_condition', table=expr.left.table.lower(),
                                   field=expr.left.name.lower(), operator=expr.key, value=expr.right.this))
    for table,col,role in sorted(declared):
        if role in ('group','order','having'):
            result.append(dict(kind=role,table=table,field=col))
    for fact in shallow.facts(ds, db, sql, last_question):
        if fact['kind']=='entity_keys':
            result.append(dict(kind='output_keys',table=fact['table'],field=fact['column'],values=fact['values']))
        elif fact['kind']=='aggregate':
            result.append(dict(kind='aggregate',table=fact['table'],field=fact['column'],
                               operation=fact['operation'],distinct=fact['distinct']))
    return list({fingerprint(f):f for f in result}.values())

def priority(fact, question, previous):
    kind = fact['kind']
    field = words(fact['field'])
    named = field not in GENERIC and len(field)>=3 and mention(question,field)
    linked = bool(REFERENCE.search(question))
    if kind=='explicit_condition':
        if mention(question,fact['value']):
            return 5
        # The older condition is an option if the target request explicitly
        # refers back. Explicit revision cues suppress implicit condition reuse.
        if linked and not re.search(r'\b(?:instead|replace|exclude|without|except)\b',question,re.I):
            return 3
    elif kind=='output_keys' and linked and (EDIT.search(question) or COUNT.search(question)
                                             or re.search(r'\b(?:these|those|them|their|this list)\b',question,re.I)):
        return 4
    elif named:
        return 4
    elif linked and kind in ('group','order','aggregate','having') and RANK.search(question):
        if mention(previous,field) or kind=='aggregate':
            return 2
    elif linked and kind=='output' and EDIT.search(question) and mention(previous,field):
        return 2
    return 0

INSTRUCTION = (
    'Earlier execution observations below represent possible readings of the preceding user turn. '
    'Use them only when the latest wording needs that observation. Preserve your own solving strategy. '
    'A verified column or previous result is evidence of what that query did, not a guarantee that '
    'the earlier interpretation was correct. When alternatives conflict, use the user words to '
    'distinguish them. Returned keys describe a population, not necessarily its requested output fields.'
)

def route(nodes, question, previous, allow_peers):
    q, prev = request_text(question), request_text(previous)
    if SCOPE_RESET.search(q):
        return [([],[],[]) for _ in nodes]
    def eligible(facts):
        ranked = [(-priority(f,q,prev),fingerprint(f),f) for f in facts]
        return [(r,k,f) for r,k,f in sorted(ranked) if r<0]
    messages=[]
    for recipient,node in enumerate(nodes):
        available = {fingerprint(f) for f in node['records']}
        own = [fact for _,_,fact in eligible(node['records'])[:3]]
        incoming = {}
        if allow_peers:
            for sender,other in enumerate(nodes):
                if sender==recipient:
                    continue
                direct = [f for f in other['records'] if fingerprint(f) not in other['received']]
                for rank,identity,fact in eligible(direct):
                    if identity not in available and identity not in node['received']:
                        incoming.setdefault(identity,(rank,identity,sender,fact))
        candidates=sorted(incoming.values())[:2]
        messages.append((own,[f for _,_,_,f in candidates],[s for _,_,s,_ in candidates]))
    return messages
