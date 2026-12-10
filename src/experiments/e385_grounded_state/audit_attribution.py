import sys,json,pickle,copy
from pathlib import Path
sys.argv=['audit','sparc']
import evaluate as V
H=V.H
T=json.loads((H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text());S=V.E.load_frozen()['sparc']['S'];cache=pickle.loads((H/'candidate_cache.pkl').read_bytes());em=pickle.loads((H/'em_cache.pkl').read_bytes());raw={d['did']:d for d in V.read('sparc')};out=dict(protocol='SParC train; posthoc attribution, labels not used for selection',pools={},new_cases=[],paired_changes={})
chains={}
for mode in V.MODES:
 cs=[]
 for t in T:
  a=raw[t['did']]['turns'][t['tid']]['arms'][mode];p=cache['sparc',a['committed_sql'],t['gold'],t['db']]['value']
  for sql,v in p['executions'].items():S._E[t['db'],sql]=v
  lab=dict(p['labels'][p['sql']]['normal'],em=em[p['sql'],t['gold'],t['db']]['value']);cs.append(dict(sql=p['sql'],raw=a['committed_sql'],r4=p['r4'],ok=lab['ts'],labels=lab,slot=7))
 chains[mode]=cs
for mode in ['baseline','copy_p6']+V.MODES:
 U=copy.deepcopy(T)
 if mode!='baseline':
  for i,t in enumerate(U):t['cands'].append(dict(copy.deepcopy(t['cands'][6] if mode=='copy_p6' else chains[mode][i]),slot=7))
 S.set_ctx(U);sel=V.C.Selector(S);selected=[]
 for i,t in enumerate(U):
  info={};c=sel.choose(t,info=info);selected.append(dict(sql=c['sql'],slot=c['slot'],labels=c['labels']))
  if mode not in V.MODES or any(x['ok'] for x in T[i]['cands']) or not chains[mode][i]['ok']:continue
  groups=[]
  for gid,indices in info.get('groups',{}).items():
   groups.append(dict(slots=[t['cands'][k]['slot'] for k in indices],sqls=[t['cands'][k]['sql'] for k in indices],ts=[t['cands'][k]['ok'] for k in indices],winner_group=gid==info.get('win')))
  tr=raw[t['did']]['turns'][t['tid']]['arms'][mode]
  out['new_cases'].append(dict(mode=mode,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],new_sql=chains[mode][i]['sql'],selected_sql=c['sql'],selected_slot=c['slot'],groups=groups,previous_state=raw[t['did']]['turns'][t['tid']-1]['arms'][mode]['grounded_state'] if t['tid'] else None,current_rewrite=tr['history_carried']))
 out['pools'][mode]=selected
for a,b in [('combined','baseline'),('combined','control'),('combined','example'),('combined','copy_p6'),('state','control')]:
 rows=[];af=[];bf=[]
 for t,x,y in zip(T,out['pools'][a],out['pools'][b]):
  af.append(x['labels']['ts']);bf.append(y['labels']['ts'])
  if x['labels']['ts']!=y['labels']['ts']:rows.append(dict(did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],after=x,before=y))
 ad=V.E.flags_dialog(T,af);bd=V.E.flags_dialog(T,bf);changes=[int(ad[d])-int(bd[d]) for d in ad]
 import numpy as np
 rng=np.random.default_rng(385);x=np.asarray(changes);boots=x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1)*100
 out['paired_changes'][a+'_vs_'+b]=dict(turn_wins=sum(v['after']['labels']['ts'] for v in rows),turn_losses=sum(v['before']['labels']['ts'] for v in rows),dialogue_wins=[d for d in ad if ad[d] and not bd[d]],dialogue_losses=[d for d in ad if bd[d] and not ad[d]],im_bootstrap_95ci=np.quantile(boots,[.025,.975]).tolist(),turns=rows)
V.save('attribution.json',out)
print('PAIRS',{k:{a:b for a,b in v.items() if a!='turns'} for k,v in out['paired_changes'].items()})
for c in out['new_cases']:print('NOVEL',c['mode'],c['did'],c['tid'],[(g['slots'],g['ts'],g['winner_group']) for g in c['groups']])
