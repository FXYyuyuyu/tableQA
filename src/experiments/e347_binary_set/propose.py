"""A single, conservative binary-category COUNT(DISTINCT)=2 -> INTERSECT repair."""
import re
import sys
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src/experiments/e346_evidence_filter'),str(ROOT/'src/experiments/e278_train_testsuite')]
from rules import schema_fields,execute,parse


def structural(sql,db,context):
    if not re.search(r'\bboth\b',context,re.I):return None
    tree=parse(sql)
    if not isinstance(tree,exp.Select) or sum(1 for _ in tree.find_all(exp.Select))!=1:return None
    if any(tree.args.get(k) for k in ['order','limit','offset','distinct','with','with_']):return None
    group=tree.args.get('group');having=tree.args.get('having')
    if not group or len(group.expressions)!=1 or not isinstance(group.expressions[0],exp.Column) or not having:return None
    eq=having.this
    if not isinstance(eq,exp.EQ):return None
    count,n=eq.left,eq.right
    if isinstance(count,exp.Literal):count,n=n,count
    if not isinstance(count,exp.Count) or not isinstance(n,exp.Literal) or n.is_string or str(n.this)!='2':return None
    if not isinstance(count.this,exp.Distinct) or len(count.this.expressions)!=1:return None
    category=count.this.expressions[0]
    if not isinstance(category,exp.Column):return None
    aliases={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
    fields,pks,_=schema_fields(db)
    def owner(col):
        if col.table:return col.table.lower() if col.table.lower() in aliases else None
        choices=[a for a,t in aliases.items() if col.name.lower() in fields.get(t,set())]
        return choices[0] if len(choices)==1 else None
    key=group.expressions[0];a=owner(key);c=owner(category)
    if not a or not c or pks.get(aliases[a])!={key.name.lower()}:return None
    projected=[]
    for p in tree.expressions:
        col=p.this if isinstance(p,exp.Alias) else p
        if not isinstance(col,exp.Column) or owner(col)!=a:return None
        projected.append(col.name.lower())
    tab=aliases[c].replace('"','""');col=category.name.replace('"','""')
    domain=execute(f'SELECT DISTINCT "{col}" FROM "{tab}" WHERE "{col}" IS NOT NULL LIMIT 3',db)
    if domain is None or len(domain)!=2 or any(not isinstance(r[0],str) for r in domain):return None
    values=[r[0] for r in domain]
    if any(not re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',context,re.I) for v in values):return None
    branches=[]
    for value in values:
        branch=tree.copy();branch.set('group',None);branch.set('having',None)
        predicate=exp.EQ(this=category.copy(),expression=exp.Literal.string(value))
        old=branch.args.get('where')
        branch.set('where',exp.Where(this=exp.and_(old.this.copy(),predicate) if old else predicate))
        branches.append(branch)
    if key.name.lower() in projected:
        result=exp.Intersect(this=branches[0],expression=branches[1],distinct=True)
        encoding='projected_key_intersection'
    else:
        # Intersect entity keys, then project once per entity. Intersecting the
        # attributes themselves would incorrectly collapse equal dates/names.
        for branch in branches:branch.set('expressions',[key.copy()])
        keys=exp.Intersect(this=branches[0],expression=branches[1],distinct=True)
        result=tree.copy()
        anchor=next(t for t in tree.find_all(exp.Table) if t.alias_or_name.lower()==a)
        fromkey='from_' if 'from_' in tree.args else 'from'
        result.set(fromkey,exp.From(this=anchor.copy()));result.set('joins',None)
        result.set('group',None);result.set('having',None)
        result.set('where',exp.Where(this=exp.In(this=key.copy(),query=exp.Subquery(this=keys))))
        encoding='key_intersection_then_entity_projection'
    return dict(sql=result.sql(dialect='sqlite'),values=values,category=category.sql(),entity_key=key.sql(),encoding=encoding)


def bag(rows):return Counter(tuple(map(repr,r)) for r in rows)


def prove(sql,proposal,db,qi,allsql):
    import gen as G
    from eval.exec_eval import remove_distinct,postprocess
    import time,sqlite3
    old=execute(sql,db);new=execute(proposal['sql'],db)
    if old is None or new is None or bag(old)!=bag(new):return None
    lits=G.sql_literals(allsql);diff=0;built=0
    for k in range(8):
        con=G.build(db,lits,f'infer-{qi}-{k}')
        try:
            def run(s):
                start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>3),10000)
                rows=con.execute(s).fetchmany(20001)
                if len(rows)>=20001:raise MemoryError('proof row budget')
                return bag(rows)
            if run(sql)!=run(proposal['sql']):return None
            diff+=run(remove_distinct(postprocess(sql)))!=run(remove_distinct(postprocess(proposal['sql'])))
            built+=1
        except (sqlite3.Error,MemoryError):return None
        finally:con.close()
    return dict(proposal,proof=dict(original_equivalent=True,inference_probes_equivalent=built,normalization_counterexamples=diff)) if diff else None
