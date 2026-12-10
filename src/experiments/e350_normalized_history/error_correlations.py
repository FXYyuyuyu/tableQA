"""Complete-run-only correlation metrics, separate from selection gating."""
import json,math,pickle
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def augment(report):
 cache=pickle.loads((H/'candidate_cache.pkl').read_bytes());extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
 for ds,protocols in report['datasets'].items():
  a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'));rows=a['turns'];tr={(str(d['did']),int(t['tid'])):t for d in map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines()) for t in d['turns']}
  from trace_integrity import validate_completed_dialogues
  validate_completed_dialogues(list(map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines())))
  for protocol,e in protocols.items():
   old=[list(map(bool,x)) for x in a['OK']]
   if protocol=='extended':
    for i,t in enumerate(rows):
     for k,s in enumerate(t['sqls']):
      if old[i][k] and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
       x=extra['\x1f'.join((s,t['gold'],t['db']))];assert not x['error'];old[i][k]=x['ok']
   for mode,m in e['chains'].items():
    suffix='normalized' if mode.endswith('_normalized') else 'raw';arm=mode[:-(len(suffix)+1)];correct=[];sig=[]
    for t in rows:
     raw=tr[(str(t['did']),int(t['tid']))]['arms'][arm]['pred_sql'] or '';packet=cache[(ds,raw,t['gold'],t['db'])]['value'];sql=packet['normalized'] if suffix=='normalized' else packet['sql'];correct.append(packet['labels'][sql]['extended' if protocol=='extended' else 'normal']['ts']);v=packet['executions'][sql];sig.append(v['sig'] if v else None)
    phi=[];same=[];n=len(rows);pa=sum(not x for x in correct)/n
    for k in range(7):
     pb=sum(not row[k] for row in old)/n;joint=sum(not x and not row[k] for x,row in zip(correct,old))/n;den=math.sqrt(pa*(1-pa)*pb*(1-pb));phi.append((joint-pa*pb)/den if den else 0)
     both=sum(not x and not row[k] for x,row in zip(correct,old));equal=sum(not x and not row[k] and s is not None and s==oldsg[k] for x,row,s,oldsg in zip(correct,old,sig,a['SG']));same.append(100*equal/max(1,both))
    m.update(mean_error_phi=sum(phi)/7,mean_wrong_same_given_both_wrong_pct=sum(same)/7)
 return report
