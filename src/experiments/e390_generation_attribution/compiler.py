"""Compile explicit two-stage query IR without model-authored prose."""
import json
import sqlglot
from sqlglot import exp

def compile_ir(raw):
 text=raw.split('</think>')[-1].strip()
 if text.startswith('```'):
  lines=text.splitlines();text='\n'.join(lines[1:-1])
 obj=json.loads(text)
 if not isinstance(obj,dict) or set(obj)!={'population_sql','answer_sql'}:raise ValueError('exactly population_sql and answer_sql required')
 nodes=[]
 for key in ['population_sql','answer_sql']:
  if not isinstance(obj[key],str):raise ValueError('SQL string required')
  parsed=sqlglot.parse(obj[key],read='sqlite')
  if len(parsed)!=1 or not isinstance(parsed[0],exp.Query):raise ValueError('single read query required')
  node=parsed[0]
  if any(isinstance(n,(exp.Insert,exp.Delete,exp.Update,exp.Create,exp.Drop,exp.Command)) for n in node.walk()):raise ValueError('read query only')
  nodes.append(node)
 population,answer=nodes
 if any(t.name.lower()=='answer_population' for t in population.find_all(exp.Table)):raise ValueError('recursive population forbidden')
 if answer.args.get('with_'):raise ValueError('answer cannot redefine population')
 tables=list(answer.find_all(exp.Table))
 if not tables or any(t.name.lower()!='answer_population' for t in tables):raise ValueError('answer must use only answer_population')
 answer=answer.with_('answer_population',as_=population)
 return answer.sql(dialect='sqlite'),obj
