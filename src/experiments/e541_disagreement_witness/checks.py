"""Build neutral, executable contrasts and attach scoped dialogue evidence."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from contextlib import closing
import re
import sqlite3
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e537_peer_edit_ceiling'))
from edits import bound, exp, key, execute, latest, ROOT, canonical_words
sys.path.insert(0,str(EXPS/'e538_scope_verification'))
from scope import evidence as scoped_history, evaluate as check_scope, public as public_scope

APPEND=re.compile(r"\b(?:also (?:show|give|display|list|include)|(?:show|give|display)\b[^?.!]{1,55}\bas well|(?:add|include)\b[^?.!]{0,36}\b(?:column|field)|(?:update|extend) this list)\b",re.I)
REFER=re.compile(r"\b(?:these|those|them|their|its|same|among|this list|also|as well|corresponding|what about|how about)\b",re.I)
RESET=re.compile(r"\b(?:instead|except|exclude|excluding|without|other than|different|start over|ignore|all those (?:on|who|with))\b",re.I)
GRAIN_CHANGE=re.compile(r"\b(?:how many|number of|count|total|average|minimum|maximum|most|least|first|last|latest|earliest|distinct|unique|per person|only one|one per)\b",re.I)
OUTPUT=re.compile(r"\b(?:show|list|give|display|return|provide|what (?:are|is))\b",re.I)
ALL_RECORDS=re.compile(r"\b(?:all|each|every|list of)\b",re.I)
COUNT_CUE=re.compile(r"\b(?:how many|(?:the )?number of|count of)\b",re.I)
EXACT_CARRY=re.compile(r"\b(?:among (?:these|those|them)|of (?:these|those|them)|"
                       r"(?:this|that|the same) (?:list|group|set)|for each of (?:these|those|them))\b",re.I)
UNIQUE=re.compile(r"\b(?:distinct|unique|different)\b",re.I)

def phrase(text,value):
    # Whole normalized words, preserving multi-token physical names.
    wanted=canonical_words(value)
    actual=canonical_words(text)
    return bool(wanted) and any(actual[i:i+len(wanted)]==wanted for i in range(len(actual)))

def final(field):
    return field.split('.')[-1].strip('"')

def projection(tree):
    cols=[e.unalias() for e in tree.expressions]
    if not cols or not all(isinstance(c,exp.Column) and not c.is_star for c in cols):
        return ()
    return tuple(key(c) for c in cols)

def tables(tree):
    return frozenset(t.name.casefold() for t in tree.find_all(exp.Table))

def scope(tree,drop=()):
    return tuple((k,key(tree.args.get(k))) for k in ('from_','joins','where','having','group','order','limit','offset','distinct')
                 if k not in drop)

def join_delta(a,b):
    if tables(a)!=tables(b) or scope(a,('from_','joins'))!=scope(b,('from_','joins')):
        return None
    def edges(tree):
        pairs=set()
        for join in tree.args.get('joins',[]):
            on=join.args.get('on')
            if not isinstance(on,exp.EQ) or not all(isinstance(x,exp.Column) for x in (on.left,on.right)):
                return None
            pairs.add(frozenset((key(on.left),key(on.right))))
        return pairs
    x,y=edges(a),edges(b)
    if x is None or y is None or len(x-y)!=1 or len(y-x)!=1:
        return None
    left,right=next(iter(x-y)),next(iter(y-x))
    if len(left & right)!=1 or len(left-right)!=1 or len(right-left)!=1:
        return None
    anchor=next(iter(left&right))
    fields=next(iter(left-right)),next(iter(right-left))
    if fields[0].split('.')[0]!=fields[1].split('.')[0] or final(fields[0])==final(fields[1]):
        return None
    return anchor,fields

def rows(ds,db,sql):
    stat,signature,_=execute(ds,db,sql)
    return signature[1] if stat in ('ok','empty') else None

def witness_rows(a,b):
    x,y=set(a),set(b)
    return {'only_first':next(iter(sorted(x-y)),None),'only_second':next(iter(sorted(y-x)),None),
            'first_rows':len(a),'second_rows':len(b)}

def grain_probe(ds,db,grouped,fine,output,removed):
    probe=fine.copy().select(*(c.copy() for c in grouped.args['group'].expressions),append=True)
    result=rows(ds,db,probe.sql(dialect='sqlite'))
    if result is None:
        return None
    grouped_rows=defaultdict(set)
    for row in result:
        grouped_rows[row[len(output):]].add(row[:len(output)])
    for group,outputs in sorted(grouped_rows.items()):
        if len(outputs)>1 and outputs & removed:
            return {'key':group,'visible_combinations':sorted(outputs)[:5],
                    'suppressed_combination':sorted(outputs&removed)[0]}
    return None

def count_style(tree):
    if len(tree.expressions)!=1 or any(tree.args.get(k) for k in ('group','having','order','limit','offset')):
        return None
    expr=tree.expressions[0].unalias()
    if not isinstance(expr,exp.Count):
        return None
    item=expr.this
    distinct=isinstance(item,exp.Distinct)
    if distinct:
        if len(item.expressions)!=1:
            return None
        item=item.expressions[0]
    if not isinstance(item,exp.Column) or item.is_star:
        return None
    return item,distinct

def count_contrast(ds,db,a,b,ar,br,i,j):
    ca,cb=count_style(a),count_style(b)
    if not ca or not cb or ca[1]==cb[1] or key(ca[0])!=key(cb[0]) or scope(a)!=scope(b) or ar==br:
        return None
    probe=a.copy()
    probe.set('expressions',[ca[0].copy()])
    members=rows(ds,db,probe.sql(dialect='sqlite'))
    repeated=next(((k,n) for k,n in Counter(members or ()).items() if n>1 and k!=('None',)),None)
    if repeated:
        return dict(kind='count_grain',slots=[j,i] if ca[1] else [i,j],anchor=key(ca[0]),
                    witness=dict(key=repeated[0],multiplicity=repeated[1],
                                 counts=witness_rows(ar,br)))
    return None

def contrasts(ds,db,sqls):
    snapshots={i:(bound(ds,db,sql),rows(ds,db,sql)) for i,sql in enumerate(sqls) if sql}
    found=[]
    for i,j in combinations(snapshots,2):
        a,ar=snapshots[i]
        b,br=snapshots[j]
        if a is None or b is None or ar is None or br is None:
            continue
        count=count_contrast(ds,db,a,b,ar,br,i,j)
        if count:
            found.append(count)
        if key(a.expressions)==key(b.expressions) and scope(a,('where',))==scope(b,('where',)) and (
            key(a.args.get('where'))!=key(b.args.get('where')) and set(ar)!=set(br)
        ):
            found.append(dict(kind='scope',slots=[i,j],anchor=None,
                              predicates=[key(t.args.get('where')) for t in (a,b)],
                              witness=witness_rows(ar,br)))
        ac,bc=projection(a),projection(b)
        if not ac or not bc:
            continue
        if ac==bc and set(ar)!=set(br):
            link=join_delta(a,b)
            if link:
                target,roles=link
                found.append(dict(kind='role',slots=[i,j],anchor=target,roles=roles,output=ac,
                                  witness=witness_rows(ar,br)))
            if all(not tree.args.get(k) for tree in (a,b) for k in ('having','limit','offset','order','distinct')) and scope(a,('group',))==scope(b,('group',)):
                for grouped,fine,lost,kept,gi,fi in ((a,b,ar,br,i,j),(b,a,br,ar,j,i)):
                    group=grouped.args.get('group')
                    if not group or fine.args.get('group'):
                        continue
                    if not all(isinstance(c,exp.Column) for c in group.expressions):
                        continue
                    excess=set(kept)-set(lost)
                    extra=grain_probe(ds,db,grouped,fine,ac,excess) if excess else None
                    if extra:
                        found.append(dict(kind='grain',slots=[gi,fi],anchor=[key(c) for c in group.expressions],
                                          output=ac,witness=extra))
        # A pure projection difference has an immediate output-shape witness,
        # even when one execution is empty.
        if scope(a)==scope(b) and set(ac)!=set(bc):
            if (set(ac)<set(bc) and len(bc)-len(ac)==1) or (set(bc)<set(ac) and len(ac)-len(bc)==1):
                found.append(dict(kind='projection',slots=[i,j],anchor=None,output=[ac,bc],
                                  witness={'columns':[len(ac),len(bc)],'first_only':sorted(set(ac)-set(bc)),
                                           'second_only':sorted(set(bc)-set(ac)), 'row_counts':[len(ar),len(br)]}))
    return found

def quote(tid,text):
    return dict(turn=tid,quote=text)

def text_proof(c,current,history,tid):
    q=latest(current)[0]
    i,j=c['slots']
    if c['kind']=='count_grain' and COUNT_CUE.search(q) and UNIQUE.search(q):
        return dict(pass_slot=j,fail_slot=i,utterances=[quote(tid,q)],reason='explicit_distinct_count')
    if c['kind']=='grain':
        if GRAIN_CHANGE.search(q) or RESET.search(q) or not OUTPUT.search(q):
            return None
        quoted=[col for col in c['output'] if phrase(q,final(col))]
        by_table=defaultdict(list)
        for col in quoted:
            by_table[col.split('.')[0]].append(col)
        fine=any((len(cols)>=2 and phrase(q,table)) or (cols and re.search(
                     rf"\b(?:each|every|all)\s+{re.escape(table.strip(chr(34)))}s?\b",q,re.I))
                 for table,cols in by_table.items())
        if fine:
            return dict(pass_slot=j,fail_slot=i,utterances=[quote(tid,q)],reason='explicit_record_attributes')
    if c['kind']=='role':
        for index,text in [(tid,q),*((r['tid'],latest(r['q'])[0]) for r in reversed(history))]:
            if index!=tid and not (REFER.search(q) and not RESET.search(q)):
                break
            if index<tid-2:
                break
            words=[phrase(text,final(role)) for role in c['roles']]
            if any(words):
                if words.count(True)==1:
                    which=words.index(True)
                    return dict(pass_slot=c['slots'][which],fail_slot=c['slots'][1-which],
                                utterances=[quote(index,text),quote(tid,q)] if index!=tid else [quote(tid,q)],
                                reason='explicit_role')
                break
            if index!=tid and (not REFER.search(text) or RESET.search(text)):
                break
    elif c['kind']=='projection' and APPEND.search(q) and not RESET.search(q):
        a,b=c['output']
        larger,smaller=(1,0) if len(b)>len(a) else (0,1)
        new=next(iter(set(c['output'][larger])-set(c['output'][smaller])))
        if phrase(q,final(new)):
            return dict(pass_slot=c['slots'][larger],fail_slot=c['slots'][smaller],
                        utterances=[quote(tid,q)],reason='explicit_append')
        if history:
            earlier=latest(history[-1]['q'])[0]
            fields=c['output'][smaller]
            if OUTPUT.search(earlier) and not GRAIN_CHANGE.search(earlier) and phrase(earlier,final(new)) and any(
                phrase(q,final(col)) for col in fields):
                return dict(pass_slot=c['slots'][larger],fail_slot=c['slots'][smaller],
                            utterances=[quote(tid-1,earlier),quote(tid,q)],reason='explicit_earlier_display')
    return None

@lru_cache(maxsize=256)
def primary_keys(ds,db,table):
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as con:
        return tuple(name.casefold() for name,pk in con.execute(
            'SELECT name,pk FROM pragma_table_info(?) WHERE pk>0 ORDER BY pk',(table,)))

def history_proof(ds,db,c,row,history,slot,sqls):
    previous=history[-1]
    q,earlier=latest(row['q'])[0],latest(previous['q'])[0]
    if RESET.search(q):
        return None
    if c['kind']=='scope' and EXACT_CARRY.search(q):
        record=scoped_history(ds,db,history,slot,row['q'])
        if not record:
            return None
        a,b=c['slots']
        checks=[check_scope(ds,db,sqls[k],record) for k in (a,b)]
        if sorted(checks)==['exclude','support']:
            selected=checks.index('support')
            return dict(pass_slot=c['slots'][selected],fail_slot=c['slots'][1-selected],
                        utterances=[quote(row['tid'],q),*[quote(x['turn'],x['quote']) for x in record['history']]],
                        reason='history_membership_scope',source=slot,history_scope=public_scope(record))
        return None
    counting=c['kind']=='count_grain' and COUNT_CUE.search(q) and EXACT_CARRY.search(q) and not UNIQUE.search(q)
    if not counting and (not APPEND.search(q) or GRAIN_CHANGE.search(q)):
        return None
    previous_sql=previous['slots'][slot]
    old=bound(ds,db,previous_sql)
    old_rows=rows(ds,db,previous_sql) if old is not None else None
    if not old_rows or not OUTPUT.search(earlier) or GRAIN_CHANGE.search(earlier):
        return None
    cols=projection(old)
    if not cols or any(old.args.get(k) for k in ('group','having','limit','offset')):
        return None
    observations=dict(history_sql=previous_sql,history_rows=len(old_rows),
                      history_example=old_rows[0],history_projection=cols)
    citations=[quote(previous['tid'],earlier),quote(row['tid'],q)]
    if counting and ALL_RECORDS.search(earlier):
        col=c['anchor']
        table,field=col.rsplit('.',1)
        if col in cols and primary_keys(ds,db,table.strip('"'))==(field.strip('"'),) and phrase(earlier,final(col)):
            index=cols.index(col)
            if any((rec[index],)==c['witness']['key'] for rec in old_rows):
                return dict(pass_slot=c['slots'][1],fail_slot=c['slots'][0],utterances=citations,
                            reason='distinct_previous_entity_keys',source=slot,history_key=col,**observations)
    if c['kind']=='projection':
        smaller,larger=sorted(range(2),key=lambda i:len(c['output'][i]))
        missing=next(iter(set(c['output'][larger])-set(c['output'][smaller])))
        common=set(c['output'][smaller])
        if missing in cols and not phrase(q,final(missing)) and phrase(earlier,final(missing)) and (
            common & set(cols) or any(phrase(q,final(col)) for col in common)
        ):
            return dict(pass_slot=c['slots'][larger],fail_slot=c['slots'][smaller],utterances=citations,
                        reason='earlier_display_retained',source=slot,**observations)
    if c['kind']=='grain' and ALL_RECORDS.search(earlier):
        selected=bound(ds,db,sqls[c['slots'][1]])
        anchors=set(c['anchor'])
        for col in sorted(set(c['output']) & set(cols)):
            physical,field=col.rsplit('.',1)
            table=physical.strip('"')
            if primary_keys(ds,db,table)!=(field.strip('"'),):
                continue
            if col in anchors or table not in tables(selected) or not phrase(earlier,final(col)):
                continue
            # Link the historical record key to the particular rows the coarse
            # candidate suppresses on the original database.
            at=cols.index(col)
            witness_at=c['output'].index(col)
            if any(rec[at]==c['witness']['suppressed_combination'][witness_at] for rec in old_rows):
                return dict(pass_slot=c['slots'][1],fail_slot=c['slots'][0],utterances=citations,
                            reason='previous_record_key',source=slot,history_key=col,**observations)
    return None
