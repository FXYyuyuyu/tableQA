"""Typed peer messages with utterance provenance and independent SQLite evidence."""
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e541_disagreement_witness'))
from checks import contrasts, bound, execute, key, exp, projection, phrase
sys.path.insert(0,str(EXPS/'e537_peer_edit_ceiling'))
from edits import latest, simple_filters, known_value

KEYS={'target','reference','scope','relation','projection','grain','order','transition'}
OPS={'preserve','replace','add','remove','specify'}
NEEDS_PRIOR=re.compile(r"\b(?:among|these|those|them|their|its|same|also|previous|as well|what about|how about|instead)\b",re.I)

def visible_user(turn):
    parts=[p.strip() for p in turn.split('|') if p.strip()]
    # A confirmed clarification is evidence of what the user adopted.
    resolved=latest(turn)[0]
    return list(dict.fromkeys([*parts[::2],resolved]))

def msg(role,turn,topic,value,operation,evidence,*,scope='current interpretation',dependencies=()):
    identity=json.dumps([turn,topic,value,operation,dependencies],sort_keys=True,ensure_ascii=False)
    return dict(id=hashlib.sha256(identity.encode()).hexdigest()[:12],semantic_key=topic,value=value,
                operation=operation,scope=scope,provenance=dict(chain=role,turn=turn),dependencies=list(dependencies),
                evidence=evidence)

def intent_units(output,questions,turn):
    facts=[]
    items=output.get('claims',[])
    if not isinstance(items,list):
        return facts
    for claim in items[:8]:
        if not isinstance(claim,dict):
            continue
        topic,val,operation,quote,at=(claim.get(field) for field in ('key','value','operation','quote','turn'))
        if not isinstance(topic,str) or topic not in KEYS or not isinstance(operation,str) or operation not in OPS:
            continue
        if not isinstance(val,str) or not 1<=len(val)<=200 or not isinstance(quote,str) or not 4<=len(quote)<=180:
            continue
        if type(at) is not int or not 0<=at<=turn or not any(quote.casefold() in q.casefold() for q in visible_user(questions[at])):
            continue
        # An exact citation proves the words were said. The proposed binding
        # is still a linguistic interpretation.
        facts.append(msg('I',turn,topic,val,operation,dict(type='quoted_user_words',turn=at,quote=quote)))
    return dedup(facts)

def logical_units(ds,db,sql,questions,turn):
    tree=bound(ds,db,sql)
    if not sql or tree is None or execute(ds,db,sql)[1] is None:
        return []
    items=[]
    for name,topic in [('where','scope'),('group','grain'),('order','order')]:
        value=key(tree.args.get(name))
        if value:
            items.append(msg('L',turn,topic,value,'specify',dict(type='query_structure',clause=name)))
    return items

def extensional_units(ds,db,sql,questions,turn):
    tree=bound(ds,db,sql)
    if not sql or tree is None:
        return []
    status,signature,_=execute(ds,db,sql)
    if status not in ('ok','empty'):
        return []
    facts=[]
    q=' '.join(visible_user(questions[turn]))
    prev=' '.join(visible_user(questions[turn-1])) if turn and NEEDS_PRIOR.search(q) else ''
    for _,test in simple_filters(tree):
        column,value=test.left,test.right
        if not value.is_string or len(value.this)<3 or not (phrase(q,value.this) or phrase(prev,value.this)):
            continue
        if known_value(ds,db,column.table,column.name,value.this):
            field=key(column)
            facts.append(msg('E',turn,'relation',dict(field=field,literal=value.this,comparison=test.key),'specify',
                          dict(type='verified_database_value',result_rows=len(signature[1])),
                          dependencies=(field,)))
    fields=projection(tree)
    if fields and 1<=len(signature[1])<=8:
        facts.append(msg('E',turn,'target',dict(output_fields=fields),'specify',
                         dict(type='query_result',row_count=len(signature[1]),sample=signature[1][:2]),
                         dependencies=fields))
    return facts

def dedup(facts):
    # Same issued claim gets one message identifier regardless of repetition.
    unique={}
    for f in facts:
        unique.setdefault(f['id'],f)
    return list(unique.values())

def observations(ds,db,producer_sql):
    out=[]
    for c in contrasts(ds,db,producer_sql):
        if c['kind'] in ('grain','count_grain'):
            out.append(dict(kind=c['kind'],key=c['anchor'],difference=c['witness']))
    return out[:3]

def packets(current,previous,q,policy):
    if policy=='private':
        return []
    items=[]
    if policy in ('current','hybrid'):
        items+=current
    if policy in ('history','hybrid') and NEEDS_PRIOR.search(q):
        items+=previous
    # Limit to a few small messages and preserve the most direct provenance.
    order={'quoted_user_words':0,'verified_database_value':1,'query_result':2}
    ranked=sorted(dedup(items),key=lambda x:(order.get(x['evidence']['type'],3),
                                            -x['provenance']['turn'],x['id']))
    return ranked[:5]
