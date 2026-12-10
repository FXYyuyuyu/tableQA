"""Read-only, explicitly limited facts about the actually submitted previous SQL."""
import hashlib,json
from functools import lru_cache
from pathlib import Path
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from mtsql.schema.scoped_values import _connection,_schema,_lookup,_ident
@lru_cache(maxsize=512)
def foreign_keys(path,stamp):
 con=_connection(path)
 try:
  sch=_schema(path,stamp);out=set()
  for _,(table,cols) in sch.items():
   for row in con.execute('PRAGMA foreign_key_list('+_ident(table)+')'):
    if row[4]:out.add(((table.lower(),row[3].lower()),(row[2].lower(),row[4].lower())))
  return out
 finally:con.close()
def snapshot(sql,db_path,questions):
 path=str(Path(db_path).resolve());p=Path(path);stamp=(p.stat().st_mtime_ns,p.stat().st_size)
 result=dict(sql_sha256=hashlib.sha256(sql.encode()).hexdigest(),meaning='Facts about previous submitted SQL, not proof it answered the question. Current question may replace its requirements.',scopes=[])
 try:
  parsed=sqlglot.parse(sql,read='sqlite')
  if len(parsed)!=1 or not isinstance(parsed[0],(exp.Select,exp.Union,exp.Intersect,exp.Except)):return dict(result,status='unparsed')
  scopes=list(traverse_scope(parsed[0]));schema=_schema(path,stamp);fks=foreign_keys(path,stamp)
 except sqlglot.errors.SqlglotError:return dict(result,status='unparsed')
 for number,scope in enumerate(scopes):
  if not isinstance(scope.expression,exp.Select):continue
  select=scope.expression
  try:sources={k.lower():v[1] for k,v in scope.selected_sources.items()}
  except sqlglot.errors.OptimizeError:result['scopes'].append(dict(scope=number,status='ambiguous_sources'));continue
  def bind(col):
   if not isinstance(col,exp.Column) or col.is_star:return None
   candidates=[]
   for alias,source in sources.items():
    if col.table and alias!=col.table.lower():continue
    if not isinstance(source,exp.Table) or source.db or source.catalog:return None
    if source.name.lower() not in schema:return None
    table,columns=schema[source.name.lower()]
    if col.name.lower() in columns:candidates.append((table,columns[col.name.lower()]))
   return candidates[0] if len(candidates)==1 else None
  item=dict(scope=number,tables={alias:(s.name if isinstance(s,exp.Table) else 'derived/unresolved') for alias,s in sources.items()},projection=[x.sql(dialect='sqlite') for x in select.expressions],clauses={k:select.args[k].sql(dialect='sqlite') for k in ['where','group','having','order','limit'] if select.args.get(k)},bindings=[],join_equalities=[],values=[])
  for col in scope.columns:
   target=bind(col);item['bindings'].append(dict(expression=col.sql(),bound=list(target) if target else None))
  for node in select.find_all(exp.EQ,exp.NEQ,exp.In):
   if node.find_ancestor(exp.Select) is not select:continue
   if isinstance(node,exp.EQ) and isinstance(node.this,exp.Column) and isinstance(node.expression,exp.Column):
    a,b=bind(node.this),bind(node.expression);pair=(tuple(x.lower() for x in a),tuple(x.lower() for x in b)) if a and b else None
    item['join_equalities'].append(dict(expression=node.sql(),declared_fk=(pair in fks or pair[::-1] in fks) if pair else None))
   pairs=[(node.this,x) for x in node.expressions] if isinstance(node,exp.In) and not node.args.get('query') else [(node.this,node.expression),(node.expression,node.this)] if not isinstance(node,exp.In) else []
   for col,lit in pairs:
    if not isinstance(lit,exp.Literal) or not lit.is_string:continue
    target=bind(col)
    if not target:continue
    try:_,status=_lookup(path,stamp,*target,lit.this)
    except Exception as exc:status='unknown:'+type(exc).__name__
    item['values'].append(dict(column=list(target),literal=lit.this,column_lookup=status,verbatim_in_questions=any(lit.this in q for q in questions),warning='Existence/verbatim occurrence does not prove this predicate is required.'))
  result['scopes'].append(item)
 result['status']='parsed';return result

def render(state):
 return '\n\nRead-only facts extracted from the PREVIOUS submitted SQL. The previous answer may be wrong. Resolve the CURRENT question; retain, replace or remove earlier requirements from the language, not from these facts alone. Unknown bindings are not evidence for a guessed mapping. A database value existing does not prove its use is justified.\n'+json.dumps(state,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\nKeep the original response format.\n'
