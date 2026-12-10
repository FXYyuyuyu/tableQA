"""Gold-free candidate repair preserving a scalar COUNT(DISTINCT column)."""
import sqlglot
from sqlglot import exp


def rewrite(sql):
    if not sql:return None
    try:tree=sqlglot.parse_one(sql,read='sqlite')
    except sqlglot.errors.SqlglotError:return None
    if not isinstance(tree,exp.Select) or len(tree.expressions)!=1:return None
    if any(tree.args.get(k) for k in ('group','having','limit','offset','with','with_')):return None
    expression=tree.expressions[0]
    count=expression.this if isinstance(expression,exp.Alias) else expression
    if not isinstance(count,exp.Count) or not isinstance(count.this,exp.Distinct):return None
    cols=count.this.expressions
    if len(cols)!=1 or not isinstance(cols[0],exp.Column) or isinstance(cols[0].this,exp.Star):return None
    column=cols[0]
    inner=tree.copy()
    inner.set('expressions',[column.copy()])
    inner.set('distinct',None)
    inner.set('order',None) # Aggregate query returns exactly one row.
    inner.set('group',exp.Group(expressions=[column.copy()]))
    not_null=exp.Not(this=exp.Is(this=column.copy(),expression=exp.Null()))
    where=inner.args.get('where')
    inner.set('where',exp.Where(this=exp.and_(where.this.copy(),not_null) if where else not_null))
    outer_count=exp.Count(this=exp.Star())
    output=exp.Alias(this=outer_count,alias=expression.args['alias'].copy()) if isinstance(expression,exp.Alias) else outer_count
    result=exp.select(output).from_(inner.subquery('_dedup_e342'))
    return result.sql(dialect='sqlite')
