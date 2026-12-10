"""Recompute selected identities on the full completed S train; assert published TS scores."""
import copy,importlib.util,json,pickle,sys
from pathlib import Path
H=Path(__file__).resolve().parents[1];sys.argv=['audit','sparc'];sp=importlib.util.spec_from_file_location('e381_select_audit_eval',H/'evaluate.py');A=importlib.util.module_from_spec(sp);sys.modules[sp.name]=A;sp.loader.exec_module(A)
r=json.loads((H/'report_sparc.json').read_text())['datasets']['sparc']['normal'];ns=A.E.load_frozen()['sparc'];S=ns['S'];table=copy.deepcopy(ns['BASE']);cache=pickle.loads((H/'candidate_cache.pkl').read_bytes());rows=list(map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines()));lookup={(str(d['did']),t['tid']):t for d in rows for t in d['turns']}
for t in table:
 for c in t['cands']:c['labels']={'ts':bool(c['ok'])}
selected={};tables={}
for mode in ['baseline']+A.MODES:
 T=copy.deepcopy(table)
 if mode!='baseline':
  for t in T:
   a=lookup[str(t['did']),int(t['tid'])]['arms'][mode];p=cache['sparc',a['committed_sql'],t['gold'],t['db']]['value']
   for sql,v in p['executions'].items():S._E[t['db'],sql]=v
   lab=p['labels'][p['sql']]['normal'];t['cands'].append(dict(sql=p['sql'],raw=a['committed_sql'],r4=p['r4'],labels=lab,ok=lab['ts'],slot=7))
 S.set_ctx(T);cs=[S.select(t,prune=False,use_route=False) for t in T];flags=[bool(c['labels']['ts']) for c in cs];metrics=A.E.metrics(T,flags);expected=r['baseline']['ts'] if mode=='baseline' else r['pools'][mode+'_add8']['metrics']['ts']
 assert all(abs(metrics[k]-expected[k])<1e-10 for k in ['qm','im']),mode
 selected[mode]=cs;tables[mode]=T
out=[]
for i,t in enumerate(table):
 record=dict(did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],old_pool_all_wrong=not any(c['ok'] for c in t['cands']),winners={})
 for m,cs in selected.items():record['winners'][m]=dict(sql=cs[i]['sql'],correct=bool(cs[i]['labels']['ts']))
 out.append(record)
pairs={}
for a,b in [('baseline','bound_state'),('p6_control','bound_state'),('rewrite2','bound_state'),('bound_first','bound_state')]:
 by={}
 for t in out:by.setdefault(str(t['did']),[]).append(t)
 ad={d:all(t['winners'][a]['correct'] for t in v) for d,v in by.items()};bd={d:all(t['winners'][b]['correct'] for t in v) for d,v in by.items()}
 pairs[a+'->'+b]=dict(dialogue_wins=[d for d in ad if bd[d] and not ad[d]],dialogue_losses=[d for d in ad if ad[d] and not bd[d]])
(H/'analysis/selection_audit.json').write_text(json.dumps(dict(pairs=pairs,turns=out),ensure_ascii=False,indent=2)+'\n');print(json.dumps(pairs))
