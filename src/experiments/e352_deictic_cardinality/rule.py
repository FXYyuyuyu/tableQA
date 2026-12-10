import re,sys
from pathlib import Path
from collections import Counter
import sqlglot
from sqlglot import exp
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'src/experiments/e346_evidence_filter'),str(ROOT/'src/experiments/e278_train_testsuite')]
from rules import schema_fields,execute
from eval.exec_eval import remove_distinct,postprocess
WORDS=dict(zip('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(),range(1,21)))

def canon_body(tree,db):
    t=tree.copy();fields,_,_=schema_fields(db)
    for sel in t.find_all(exp.Select):
        tabs=[x for x in sel.find_all(exp.Table) if x.find_ancestor(exp.Select) is sel]
        al={x.alias_or_name.lower():x.name.lower() for x in tabs}
        if len(set(al.values()))!=len(tabs):return None
        for c in sel.find_all(exp.Column):
            if c.find_ancestor(exp.Select) is not sel:continue
            if c.table:
                if c.table.lower() in al:c.set('table',exp.to_identifier(al[c.table.lower()]))
            else:
                choices=[tb for tb in al.values() if c.name.lower() in fields.get(tb,set())]
                if len(choices)!=1:return None
                c.set('table',exp.to_identifier(choices[0]))
        for tab in tabs:tab.set('alias',None)
    t.set('expressions',[exp.Star()]);t.set('limit',None);t.set('distinct',None)
    return t.sql(dialect='sqlite').lower()

def propose(sql,previous,db,q,prev_q):
    m=re.search(r'\b(?:these|those)\s+(\d+|'+'|'.join(WORDS)+r')\b',q,re.I)
    if not m or not re.search(r'\b(how many|number of|count|total)\b',prev_q,re.I):return None
    if re.search(r'\b(first|top|random|sample|any|at most|up to)\b',q,re.I):return None
    n=int(m.group(1)) if m.group(1).isdigit() else WORDS[m.group(1).lower()]
    try:t=sqlglot.parse_one(sql or '',read='sqlite');p=sqlglot.parse_one(previous or '',read='sqlite')
    except sqlglot.errors.SqlglotError:return None
    if not isinstance(t,exp.Select) or not isinstance(p,exp.Select):return None
    if any(t.args.get(k) for k in ['order','offset','group','having','with','with_']):return None
    if any(p.args.get(k) for k in ['order','limit','offset','group','having','distinct','with','with_']):return None
    lim=t.args.get('limit')
    if not lim or not isinstance(lim.expression,exp.Literal) or lim.expression.is_string or str(lim.expression.this)!=str(n):return None
    if any(not isinstance(x.this if isinstance(x,exp.Alias) else x,exp.Column) for x in t.expressions):return None
    if len(p.expressions)!=1:return None
    agg=p.expressions[0];agg=agg.this if isinstance(agg,exp.Alias) else agg
    if not isinstance(agg,exp.Count) or isinstance(agg.this,exp.Distinct):return None
    if not isinstance(agg.this,exp.Star):
        if not isinstance(agg.this,exp.Column):return None
        _,pks,_=schema_fields(db);names={x.alias_or_name.lower():x.name.lower() for x in p.find_all(exp.Table)}
        if agg.this.table:tab=names.get(agg.this.table.lower())
        else:
            owners=[tb for tb in names.values() if agg.this.name.lower() in pks.get(tb,set())]
            tab=owners[0] if len(owners)==1 else None
        if not tab or pks.get(tab)!={agg.this.name.lower()}:return None
    a=canon_body(t,db);b=canon_body(p,db)
    if a is None or a!=b:return None
    newsql=re.sub(r'\s+LIMIT\s+'+str(n)+r'\s*;?\s*$','',sql,flags=re.I)
    if newsql==sql:return None
    count=execute(previous,db);rows=execute(newsql,db)
    if count is None or len(count)!=1 or count[0]!=(n,) or rows is None or len(rows)!=n:return None
    return dict(sql=newsql,n=n,previous=previous)

def prove(sql,p,db,index,all_sql):
    import gen as G
    import time,sqlite3
    from collections import Counter
    norm=lambda s:remove_distinct(postprocess(s));lits=G.sql_literals(all_sql+[p['previous']]);truncated=0
    for k in range(8):
        con=G.build(db,lits,f'e352-{index}-{k}')
        try:
            def run(s):
                start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>3),10000)
                rows=con.execute(s).fetchmany(20001)
                if len(rows)>20000:raise OverflowError('row cap')
                return rows
            checks=[]
            for fn in [lambda s:s,norm]:
                count=run(fn(p['previous']));new=run(fn(p['sql']));old=run(fn(sql))
                if len(count)!=1 or len(count[0])!=1 or count[0][0]!=len(new):return None
                checks.append(Counter(map(tuple,new))!=Counter(map(tuple,old)))
            truncated+=all(checks)
        except (sqlite3.Error,OverflowError):return None
        finally:con.close()
    return dict(p,proof=dict(matched_count_copies=8,truncating_copies=truncated)) if truncated>=2 else None
