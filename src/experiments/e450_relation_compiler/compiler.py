from contextlib import closing
from pathlib import Path
import re,sqlite3
from sqlglot import exp,parse,errors

def compile_answer(answer,path):
    parts={}
    for name in ('INNER','OUTER'):
        matches=re.findall(r'^\s*'+name+r':\s*(.+?)\s*$',answer,flags=re.M|re.I)
        if len(matches)!=1:return None,'no_pair'
        try:seq=parse(matches[0],read='sqlite')
        except (ValueError,errors.SqlglotError):return None,'parse'
        if len(seq)!=1 or not isinstance(seq[0],exp.Select) or seq[0].args.get('with_'):return None,'not_select'
        parts[name]=seq[0]
    inner,outer=parts['INNER'],parts['OUTER']
    names=[p.alias_or_name.casefold() for p in inner.expressions]
    if not names or len(set(names))!=len(names) or any(not n or n=='*' for n in names):return None,'interface'
    count=lambda t:sum(x.name.casefold()=='__scope' for x in t.find_all(exp.Table))
    if count(inner) or count(outer)!=1:return None,'reference'
    query=outer.with_('__scope',as_=inner).sql(dialect='sqlite')
    try:
        with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)) as con:
            con.execute('EXPLAIN QUERY PLAN '+query).fetchall()
    except (sqlite3.Error,sqlite3.Warning):return None,'unbound'
    return query,'compiled'
