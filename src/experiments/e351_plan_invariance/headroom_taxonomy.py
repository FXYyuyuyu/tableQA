#!/usr/bin/env python3
"""Train-only decomposition of the fixed 37/57 same-original-cluster headroom; no gold text."""
import json,pickle,re
from pathlib import Path
from collections import Counter,defaultdict
import sqlglot
from sqlglot import exp
H=Path(__file__).resolve().parent;R=H.parents[2]

def features(sql):
 try:t=sqlglot.parse_one(sql,read='sqlite')
 except Exception:return {'parse':'error'}
 aliases={x.alias_or_name.lower():x.name.lower() for x in t.find_all(exp.Table)}
 for c in t.find_all(exp.Column):
  if c.table and c.table.lower() in aliases:c.set('table',exp.to_identifier(aliases[c.table.lower()]))
 for a in t.find_all(exp.Table):a.set('alias',None)
 def s(x):return x.sql(dialect='sqlite').lower() if x is not None else None
 root=t if isinstance(t,exp.Select) else next(t.find_all(exp.Select),None)
 return dict(root=type(t).__name__,projection=[s(x) for x in root.expressions] if root else [],
  tables=sorted(x.name.lower() for x in t.find_all(exp.Table)),joins=len(list(t.find_all(exp.Join))),
  where=s(root.args.get('where')) if root else None,group=s(root.args.get('group')) if root else None,
  having=s(root.args.get('having')) if root else None,order=s(root.args.get('order')) if root else None,
  limit=s(root.args.get('limit')) if root else None,distinct=bool(root and root.args.get('distinct')),
  aggregate=[s(x) for x in t.find_all(exp.AggFunc)],nested=max(0,len(list(t.find_all(exp.Select)))-1))

def main():
 output={};cases=[]
 for ds in ['sparc','cosql']:
  a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))
  fb=json.loads((R/f'src/experiments/e350_normalized_history/feedback_{ds}.json').read_text());hist=defaultdict(list);stats=Counter()
  for i,t in enumerate(a['turns']):
   hist[str(t['did'])].append(t['q'])
   if a['WOK'][i]:continue
   correct=[s for s,ok,sg in zip(t['sqls'],a['OK'][i],a['SG'][i]) if ok and sg==a['w_sig'][i]]
   if not correct:continue
   assert (fb[i]['did'],fb[i]['tid'],fb[i]['db'],fb[i]['q'])==(str(t['did']),int(t['tid']),t['db'],t['q'])
   selected=fb[i]['raw'];f=features(selected)
   distinct=[]
   for s in dict.fromkeys(correct):
    g=features(s);diff=[k for k in f if f[k]!=g[k]];distinct.append(dict(sql=s,differences=diff,features=g))
   stats['turns']+=1
   for k in f:stats[k+'_differs']+=any(k in d['differences'] for d in distinct)
   stats['selected_has_unordered_limit']+=bool(f['limit'] and not f['order'])
   stats['selected_has_group']+=bool(f['group'])
   cases.append(dict(dataset=ds,did=str(t['did']),tid=int(t['tid']),db=t['db'],questions=hist[str(t['did'])].copy(),selected=selected,selected_features=f,correct_original_cluster_candidates_evaluation_only=distinct))
  output[ds]=dict(stats)
 (H/'headroom_taxonomy.json').write_text(json.dumps(output,indent=2)+'\n');(H/'headroom_cases_no_gold.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases));print(json.dumps(output,indent=2))
 for c in cases:
  if c['dataset']=='cosql' and (c['selected_features']['limit'] or ('left' in c['selected'].lower() and 'count' in c['selected'].lower())):
   print(c['did'],c['tid'],c['questions']);print('selected',c['selected']);print('alternative',[x['sql'] for x in c['correct_original_cluster_candidates_evaluation_only']])
if __name__=='__main__':main()
