"""e325:去 CAST 包装(候选级，R1/R2/R4 之后、投票之前)。gold(Spider 系标注)从不写 CAST,模型常写 ORDER BY CAST(x AS INTEGER) 等。
部署栈经环境变量 UNCAST=1 启用(multiswap_det.build、sel._prep_one 两处同一函数)。"""
import re
import sqlglot
from sqlglot import exp


def uncast(sql):
    if not sql or not re.search(r'\bcast\s*\(', sql, re.I): return sql
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return sql
    return a.transform(lambda n: n.this if isinstance(n, exp.Cast) else n).sql(dialect='sqlite')
