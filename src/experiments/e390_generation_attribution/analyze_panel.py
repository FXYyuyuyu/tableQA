"""Descriptive structure and cost audit; no scoring or changing candidates."""
import json,collections
from pathlib import Path
import sqlglot
from sqlglot import exp
H=Path(__file__).resolve().parent

def structure(sql):
 try:
  t=sqlglot.parse_one(sql,read='sqlite')
  if t is None:return None
  # CTE scaffolding alone is not counted as a meaningful new implementation.
  tables=sorted({n.name.lower() for n in t.find_all(exp.Table) if n.name.lower()!='answer_population'})
  joins=sum(1 for _ in t.find_all(exp.Join));ags=sorted(n.key for n in t.walk() if isinstance(n,exp.AggFunc))
  return dict(tables=tables,joins=joins,aggregates=ags,group=sum(1 for _ in t.find_all(exp.Group)),negation=sum(1 for _ in t.find_all(exp.Not)),set_ops=sorted(n.key for n in t.walk() if isinstance(n,(exp.Union,exp.Intersect,exp.Except))),limit=sum(1 for _ in t.find_all(exp.Limit)))
 except Exception:return None

def main():
 rows=list(map(json.loads,(H/'panel_outputs.jsonl').read_text().splitlines()));assert len(rows)==76
 changes={};cases=[]
 for arm in ['set_ir','rows_ir']:
  n=0
  for row in rows:
   before=structure(row['arms']['p6_a']['sql']);after=structure(row['arms'][arm]['sql']);different=bool(before is not None and after is not None and before!=after);n+=different
   cases.append(dict(did=row['did'],arm=arm,before=before,after=after,coarse_structure_changed=different,compile_error=row['arms'][arm]['compile_error']))
  changes[arm]=n
 events=list(map(json.loads,(H/'stream_requests.jsonl').read_text().splitlines()));complete=[e for e in events if e['state']=='complete']
 cost=dict(completed_calls=len(complete),failed_calls=sum(e['state']=='failed' for e in events),prompt_tokens=sum((e.get('usage') or {}).get('prompt_tokens',0) for e in complete),completion_tokens=sum((e.get('usage') or {}).get('completion_tokens',0) for e in complete))
 (H/'structure_cost_audit.json').write_text(json.dumps(dict(structure_changed_vs_p6=changes,cost=cost,cases=cases,limitations='Coarse AST shape change is not semantic correctness or mechanism causality; CTE wrappers themselves are excluded.'),ensure_ascii=False,indent=2)+'\n')
 print(changes,cost)
if __name__=='__main__':main()
