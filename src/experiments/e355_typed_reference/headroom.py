#!/usr/bin/env python3
import json,pickle
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def main():
 events=list(map(json.loads,(H/'events.jsonl').read_text().splitlines()));cases=list(map(json.loads,(H/'cases.jsonl').read_text().splitlines()));cache=pickle.loads((H/'work_cache.pkl').read_bytes());rep=json.loads((H/'report.json').read_text());out={}
 for ds in ['sparc','cosql']:
  a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'));at={(str(t['did']),int(t['tid'])):i for i,t in enumerate(a['turns'])};old=list(map(bool,a['WOK']));covered=[any(row) for row in a['OK']]
  same=[covered[i] and not old[i] and any(ok and sg==a['w_sig'][i] for ok,sg in zip(a['OK'][i],a['SG'][i])) for i in range(len(old))]
  dsr={'baseline_headroom':sum(c and not x for c,x in zip(covered,old)),'original_same_cluster_headroom':sum(same),'candidate_labels':{},'arms':{}}
  wins=losses=correct=0
  for c in cases:
   if c['dataset']!=ds:continue
   value=cache[('train_label',(ds,c['proposal'],c['gold'],c['db']))]['value']['normal'];before=bool(a['OK'][c['index']][c['slot']]);wins+=value and not before;losses+=before and not value;correct+=value
  dsr['candidate_labels']=dict(after_correct=correct,fixed=wins,broken=losses)
  for policy in ['raw','signature']:
   for action in ['baseline','repair']:
    chosen=old.copy();pool=[list(map(bool,row)) for row in a['OK']]
    if action=='repair':
     for c in cases:
      if c['dataset']==ds:pool[c['index']][c['slot']]=cache[('train_label',(ds,c['proposal'],c['gold'],c['db']))]['value']['normal']
    for e in events:
     if e['dataset']==ds and not e['extended'] and e['policy']==policy and e['action']==action:
      i=at[(str(e['did']),int(e['tid']))];assert old[i]==bool(e['before_ok']);chosen[i]=bool(e['after_ok'])
    target=rep['datasets'][ds]['frozen'][policy+'_'+action]['qm'];assert abs(100*sum(chosen)/len(chosen)-target)<1e-8
    dsr['arms'][policy+'_'+action]=dict(pool_has_answer_but_wrong=sum(any(p) and not w for p,w in zip(pool,chosen)),solved_from_original_same_cluster=sum(s and w for s,w in zip(same,chosen)),original_headroom_still_wrong=sum(c and not b and not w for c,b,w in zip(covered,old,chosen)),solved_from_original_pool=sum(c and not b and w for c,b,w in zip(covered,old,chosen)),lost_original_coverage=[dict(did=a['turns'][i]['did'],tid=a['turns'][i]['tid']) for i,(old_cover,row) in enumerate(zip(covered,pool)) if old_cover and not any(row)])
  out[ds]=dsr
 (H/'headroom.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
