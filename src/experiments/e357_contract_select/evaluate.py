#!/usr/bin/env python3
import copy,json,os,sys
from pathlib import Path
from collections import defaultdict
H=Path(__file__).resolve().parent;R=H.parents[2];os.chdir(R)
os.environ.update(UGROUND='1',IXPREF='1',NOJ2='1',NOR4PREF='1',UNCAST='1',R2_PREC='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path[:0]=[str(R),str(R/'src'),str(H)]
from selector import Selector

def met(table,ok):
 d=defaultdict(list)
 for t,o in zip(table,ok):d[str(t['did'])].append(o)
 return dict(qm=100*sum(ok)/len(ok),im=100*sum(all(v) for v in d.values())/len(d)),{k:all(v) for k,v in d.items()}
def main():
 report={'datasets':{}};all_events=[]
 extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
 for ds in ['sparc','cosql']:
  sys.argv=['eval',ds,'train'];ns={'__name__':'frozen_selector'};src=(R/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0];exec(compile(src,'frozen','exec'),ns)
  S=ns['S'];base=ns['BASE'];S.set_ctx(base);before=[S.select(t,prune=False,use_route=False) for t in base]
  selector=Selector(S);after=[selector.choose(t) for t in base];result={}
  # No stored candidate or SQL can be mutated by a selection-only intervention.
  assert all(a['sql'] in [c['sql'] for c in t['cands']] for t,a in zip(base,after))
  for ext in ([False,True] if ds=='cosql' else [False]):
   def ok(t,c):
    if not ext or not c['ok'] or not (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():return bool(c['ok'])
    v=extra['\x1f'.join((c['sql'],t['gold'],t['db']))];assert not v['error'];return bool(v['ok'])
   b=[ok(t,c) for t,c in zip(base,before)];a=[ok(t,c) for t,c in zip(base,after)];bm,bd=met(base,b);am,ad=met(base,a)
   am.update(delta_qm=am['qm']-bm['qm'],delta_im=am['im']-bm['im'],turn_wins=sum(x and not y for x,y in zip(a,b)),turn_losses=sum(y and not x for x,y in zip(a,b)),dialogue_wins=sum(ad[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not ad[d] for d in bd))
   result['extended' if ext else 'frozen']=dict(baseline=bm,selected=am)
  report['datasets'][ds]=result
  all_events += [dict(dataset=ds,**e) for e in selector.events]
  print('RESULT',ds,result,flush=True)
 xs=[d['frozen']['selected'] for d in report['datasets'].values()];report['train_gate']=all(x['delta_qm']>=0 and x['delta_im']>=0 for x in xs) and any(x['delta_im']>0 for x in xs)
 report['candidate_pool_unchanged']=True
 (H/'report.json').write_text(json.dumps(report,indent=2)+'\n');(H/'events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in all_events));(H/'status.json').write_text(json.dumps(dict(state='complete',train_gate=report['train_gate']),indent=2)+'\n')
if __name__=='__main__':
 try:main()
 except Exception as exc:
  (H/'status.json').write_text(json.dumps(dict(state='failed',error=repr(exc)),indent=2)+'\n');raise
