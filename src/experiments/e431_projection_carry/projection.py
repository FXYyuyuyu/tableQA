from collections import Counter
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import sys
import time
from sqlglot import exp

EXPS=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(EXPS/'e430_entity_relation'))
from relation import entity_relation, parse

REFERENCE = set('their them those these its his her hers him he she that this they it'.split())
FILLER = set('what which are is were was be of in the a an and for please tell give show list display me us do does have has can could you all also about then how called'.split())


def tokens(text):
    text=re.sub(r'(?<=[a-z])(?=[A-Z])',' ',text)
    def stem(w):
        if w in REFERENCE or w in FILLER:return w
        if w.endswith('ies'):return w[:-3]+'y'
        return w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith('ss') else w
    return {stem(w) for w in re.findall(r"[a-z0-9]+",text.lower())}


def observed(con,sql):
    deadline=time.monotonic()+3
    con.set_progress_handler(lambda:int(time.monotonic()>deadline),5000)
    cur=con.execute(sql)
    rows=cur.fetchmany(10001)
    if len(rows)>10000:raise ValueError('row limit')
    return rows


def propose(question,sql,previous,questions,database,tables):
    words=tokens(question)
    if not (words & REFERENCE) or not previous:return sql,'ineligible'
    relation=entity_relation(previous,question,tables)
    now=parse(sql)
    if not relation or not isinstance(now,exp.Select) or not now.args.get('from_'):return sql,'ineligible'
    table=now.args['from_'].this
    if not isinstance(table,exp.Table) or table.name.lower()!=relation[0].lower():return sql,'ineligible'
    if any(now.args.get(k) for k in ('group','having','order','limit','distinct','joins','with_','offset','qualify')):return sql,'ineligible'
    cols=now.expressions
    if not cols or not all(isinstance(c,exp.Column) and not c.is_star and (not c.table or c.table.lower()==table.alias_or_name.lower()) for c in cols):return sql,'ineligible'
    fields=set.union(*(tokens(c.name) for c in cols))
    if not words & fields or words-REFERENCE-FILLER-fields-tokens(table.name):return sql,'ineligible'
    before=parse(previous)
    projected=[exp.Column(this=c.this.copy()) for c in cols]
    derived=before.select(*projected,append=False)
    if now==derived:return sql,'same'
    condition=now.args.get('where')
    copied=None
    if condition:
        pred=condition.this
        if not isinstance(pred,exp.EQ) or not isinstance(pred.left,exp.Column) or not isinstance(pred.right,exp.Literal):return sql,'ineligible'
        indices=[i for i,c in enumerate(before.expressions) if isinstance(c,exp.Column) and c.name.lower()==pred.left.name.lower()]
        copied=str(pred.right.this).strip().casefold()
        if not copied or not indices or any(copied in q.casefold() for q in questions):return sql,'ineligible'
    candidate=derived.sql(dialect='sqlite')
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            con.execute('BEGIN')
            a,b=observed(con,sql),observed(con,candidate)
            if not b:return sql,'empty'
            if condition:
                values=observed(con,previous)
                if len(values)!=1 or not any(str(values[0][i]).strip().casefold()==copied for i in indices):return sql,'no_witness'
                def bag(rows):return Counter(tuple((type(v),v) for v in row) for row in rows)
                if bag(a)!=bag(b):return sql,'disagree'
            elif len(a)<=len(b):return sql,'no_restriction'
    except (sqlite3.Error,ValueError,UnicodeError):return sql,'unavailable'
    return candidate,'observed_literal' if condition else 'lost_scope'
