"""e178:写入历史前的确定性形状修正(AST)——只用于排序 / HAVING 的聚合不入 SELECT。
等价于"禁止 SELECT 出现只用于排序的聚合"的语法约束,但在生成后做(该约束依赖 SELECT 之后的 ORDER BY / HAVING,
上下文相关,无法用文法在解码时表达;且 think 模式内联推理与引导解码不兼容)。
规则来源 e158 H1(无条件版)+ e177 的 HAVING 版;train 镜像 A4 上 改对 26 / 改坏 11(H1b 条件版 15 / 5)。"""
import sqlglot
from sqlglot import exp


def _drop_order_agg(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('order'): return None
    oaggs = {a.sql().lower() for o in s.args['order'].expressions for a in o.find_all(exp.AggFunc)}
    oalias = {o.this.name.lower() for o in s.args['order'].expressions if isinstance(o.this, exp.Column)}
    keep, drop = [], []
    for e in s.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        hit = isinstance(inner, exp.AggFunc) and (inner.sql().lower() in oaggs or (isinstance(e, exp.Alias) and e.alias.lower() in oalias))
        (drop if hit else keep).append(e)
    if not drop or not keep or any(x.find(exp.AggFunc) for x in keep): return None
    for e in drop:
        if isinstance(e, exp.Alias):
            for o in s.args['order'].expressions:
                if isinstance(o.this, exp.Column) and o.this.name.lower() == e.alias.lower(): o.set('this', e.this.copy())
    s.set('expressions', keep)
    return t.sql(dialect='sqlite')


def _drop_having_agg(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('having') or s.args.get('order'): return None
    hag = {a.sql().lower() for a in s.args['having'].find_all(exp.AggFunc)}
    keep = [e for e in s.expressions if not ((e.this if isinstance(e, exp.Alias) else e).sql().lower() in hag)]
    if len(keep) == len(s.expressions) or not keep or any(x.find(exp.AggFunc) for x in keep): return None
    s.set('expressions', keep)
    return t.sql(dialect='sqlite')


def fix(sql):
    """返回修正后的 SQL;不适用时返回原 SQL。"""
    return _drop_order_agg(sql) or _drop_having_agg(sql) or sql
