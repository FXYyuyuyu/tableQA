#!/usr/bin/env python3
import json,pickle
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def main():
 ev=list(map(json.loads,(H/'events.jsonl').read_text().splitlines()));rep=json.loads((H/'report.json').read_text());out={}
 for ds in ['sparc','cosql']:
  a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'));at={(str(t['did']),int(t['tid'])):i for i,t in enumerate(a['turns'])};chosen=list(map(bool,a['WOK']));covered=[any(row) for row in a['OK']]
  same=[not a['WOK'][i] and any(ok and sg==a['w_sig'][i] for ok,sg in zip(a['OK'][i],a['SG'][i])) for i in range(len(chosen))]
  changes=[]
  for e in ev:
   if e['dataset']!=ds:continue
   i=at[(str(e['did']),int(e['tid']))];slot=list(a['turns'][i]['sqls']).index(e['after']);chosen[i]=bool(a['OK'][i][slot]);changes.append(dict(**e,after_slot=slot,before_ok=bool(a['WOK'][i]),after_ok=chosen[i]))
  assert abs(100*sum(chosen)/len(chosen)-rep['datasets'][ds]['frozen']['selected']['qm'])<1e-8
  out[ds]=dict(before_headroom=sum(c and not w for c,w in zip(covered,a['WOK'])),after_headroom=sum(c and not w for c,w in zip(covered,chosen)),original_same_cluster_headroom=sum(same),solved_original_same_cluster=sum(s and w for s,w in zip(same,chosen)),lost_coverage=0,candidate_sql_labels_unchanged=True,changes=changes)
 (H/'headroom.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print({ds:{k:v for k,v in x.items() if k!='changes'} for ds,x in out.items()})
if __name__=='__main__':main()
