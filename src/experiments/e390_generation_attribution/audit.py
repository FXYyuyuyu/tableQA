"""Offline structural attribution census. Gold is diagnostic only, never a prompt."""
import json
from pathlib import Path
from collections import Counter,defaultdict
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
H=Path(__file__).resolve().parent;P=H.parent
rows=json.loads((P/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text())
def shape(sql):
 try:
  a=sqlglot.parse_one(sql,read='sqlite')
  if not isinstance(a,exp.Query):return dict(error='not query')
  # Resolve aliases independently per scope, including correlated parent bindings.
  for scope in traverse_scope(a):
   for col in scope.columns:
    if not col.table:continue
    s=scope
    while s is not None:
     source=s.sources.get(col.table)
     if isinstance(source,exp.Table):col.set('table',exp.to_identifier(source.name.lower()));break
     if source is not None:break
     s=s.parent
  def norm(x):
   y=x.copy()
   for n in y.walk():
    if isinstance(n,exp.Identifier):n.set('this',n.name.lower())
    if isinstance(n,exp.Alias):n.replace(n.this)
   return y.sql(dialect='sqlite',normalize=True)
  def collect(cls):return sorted(norm(x) for x in a.find_all(cls))
  return dict(tables=sorted({x.name.lower() for x in a.find_all(exp.Table)}),projection=[sorted(norm(x) for x in s.expressions) for s in a.find_all(exp.Select)],joins=sorted(norm(j.args['on']) for j in a.find_all(exp.Join) if j.args.get('on')),where=collect(exp.Where),having=collect(exp.Having),group=collect(exp.Group),aggregate=sorted(norm(x) for x in a.walk() if isinstance(x,exp.AggFunc)),order=collect(exp.Order),limit=collect(exp.Limit),set_ops=sorted(type(x).__name__ for x in a.walk() if isinstance(x,(exp.Union,exp.Except,exp.Intersect))),subqueries=sum(1 for _ in a.find_all(exp.Subquery)))
 except Exception as exc:return dict(error=type(exc).__name__)
lookup={(str(t['did']),t['tid']):t for t in rows};hist=defaultdict(list)
for t in rows:hist[str(t['did'])].append(t['q'])
counts=Counter();cases=[];first={}
for t in rows:
 if any(c['labels']['ts'] for c in t['cands']):continue
 key=(str(t['did']),t['tid']);g=shape(t['gold']);cs=[shape(c['sql']) for c in t['cands']]
 # Exact component equality is descriptive, not semantic equivalence or a repair oracle.
 absent=[k for k in g if k!='error' and all(c.get(k)!=g[k] for c in cs)]
 counts.update(absent);first.setdefault(str(t['did']),t['tid'])
 cases.append(dict(did=t['did'],tid=t['tid'],db=t['db'],questions=hist[str(t['did'])][:t['tid']+1],gold=t['gold'],gold_shape=g,candidates=[dict(slot=c['slot'],sql=c['sql'],shape=s) for c,s in zip(t['cands'],cs)],gold_component_absent_from_all_seven=absent))
novel=[]
for experiment in ['e381_bound_query_state','e385_grounded_state','e386_state_causality']:
 rp=P/experiment/'report_sparc.json'
 if not rp.exists():continue
 report=json.loads(rp.read_text())['datasets']['sparc']['normal']
 traces={d['did']:d for d in map(json.loads,(P/experiment/'dialogs_sparc.jsonl').read_text().splitlines())}
 for mode,info in report['chains'].items():
  for n in info.get('novel_cases',[]):
   t=lookup[str(n['did']),n['tid']];tr=traces[str(n['did'])]['turns'][n['tid']]['arms'][mode];s=shape(n['sql']);g=shape(t['gold']);old=[shape(c['sql']) for c in t['cands']]
   novel.append(dict(experiment=experiment,arm=mode,did=n['did'],tid=n['tid'],db=t['db'],questions=hist[str(t['did'])][:n['tid']+1],sql=n['sql'],gold=t['gold'],response=tr['response'],read_state=tr.get('read_state_sha256'),shape=s,changed_vs_p6=[k for k in s if s[k]!=old[6].get(k)],gold_components_newly_matched=[k for k in g if k!='error' and s.get(k)==g[k] and all(o.get(k)!=g[k] for o in old)],causal_status='observed structural change; prompt intervention causality unproved'))
summary=dict(dataset='sparc',split='train',turns=len(rows),pool_all_wrong_turns=len(cases),pool_all_wrong_first_turns=sum(t['tid']==0 for t in cases),dialogs_with_all_wrong=len(first),earliest_all_wrong_at_first=sum(t==0 for t in first.values()),component_absence_counts=dict(counts),novel_records=len(novel),unique_novel_turns=len({(n['did'],n['tid']) for n in novel}),limitations=['Component mismatches overlap; not semantic error labels.','Alias resolution is scope aware; unqualified/derived columns are not forcibly bound.','Gold annotations may be wrong; requires question/schema audit before supervision.','Gold/component census cannot establish mechanism causality.'])
for name,obj in [('summary.json',summary),('all_wrong_dossiers.json',cases),('novel_attribution.json',novel)]: (H/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False))
