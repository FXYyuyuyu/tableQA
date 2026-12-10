#!/usr/bin/env python3
import datetime,hashlib,json,os,pickle,signal,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];os.chdir(R);D=R/'src/experiments/e358_select_fullstack';L=R/'src/experiments/e350_normalized_history';P=H/'pipeline_status.json'
P.write_text(json.dumps(dict(state='waiting_train'),indent=2)+'\n')
while not (H/'status.json').exists():time.sleep(5)
while True:
 status=json.loads((H/'status.json').read_text())
 if status.get('state') in ['complete','failed']:break
 time.sleep(5)
paused=False
try:
 if status['state']=='failed':raise RuntimeError(status)
 report=json.loads((H/'report.json').read_text());gate=report['train_gate']
 if gate:
  # Free the sole CPU evaluation pool; GPU generation is untouched.
  cp=L/'candidate_cache.pkl';pickle.loads(cp.read_bytes())
  groups=set()
  for row in subprocess.check_output(['ps','-eo','pid,pgid,args'],text=True).splitlines():
   cols=row.strip().split(None,2)
   if len(cols)==3 and cols[2].startswith(str(Path(sys.executable))+' -u src/experiments/e350_normalized_history/evaluate.py '):groups.add(int(cols[1]))
  for pg in groups:
   assert pg!=os.getpgrp();os.killpg(pg,signal.SIGTERM);paused=True
  (L/'evaluation_status.json').write_text(json.dumps(dict(state='paused_for_e358_single_pool'),indent=2)+'\n')
  P.write_text(json.dumps(dict(state='dev_running'),indent=2)+'\n');env=dict(os.environ,PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  with (D/'run.log').open('w') as f:subprocess.run([sys.executable,str(D/'run.py')],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
  with (D/'analysis.log').open('w') as f:subprocess.run([sys.executable,str(R/'src/experiments/e345_dev_fullstack/analyze.py'),str(D)],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
 else:
  (D/'status.json').write_text(json.dumps(dict(state='skipped',reason='e357 train gate failed'),indent=2)+'\n')
 P.write_text(json.dumps(dict(state='complete',train_gate=gate,dev_ran=gate,completed_at=datetime.datetime.now().isoformat()),indent=2)+'\n')
except Exception as exc:
 P.write_text(json.dumps(dict(state='failed',error=repr(exc)),indent=2)+'\n');raise
finally:
 if paused:
  subprocess.run(['tmux','new-session','-d','-s','e350_eval_after_e358','sh src/experiments/e350_normalized_history/label_queue.sh >> src/experiments/e350_normalized_history/evaluate.log 2>&1'],check=True)
