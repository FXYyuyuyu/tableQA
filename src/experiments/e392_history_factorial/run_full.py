"""Resumeable full-train queue, then one bounded evaluation stage."""
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];os.chdir(R)
os.environ.update(PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def status(state,**kw):
 p=H/'workflow_status.tmp';p.write_text(json.dumps(dict(state=state,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),**kw),indent=2));p.replace(H/'workflow_status.json')
try:
 smoke=json.loads((H/'smoke_status.json').read_text());assert smoke['per_chain_think_fixed'] and smoke['pass_first_turn_identity'] and smoke['state']=='complete'
 for script in ['test_history.py','check_services.py']:
  with (H/'full_preflight.log').open('a') as f:subprocess.run([sys.executable,str(H/script)],stdout=f,stderr=subprocess.STDOUT,check=True)
 files=[H/x for x in ['history.py','smoke.py','generate_full.py','evaluate_full.py','PREREG.md']]
 runs='e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2 e326t_e055fp_lesson e326t_plan1 e326t_edit e326t_e170fix e326t_e005 e326t_a7ng e326t_chainrw'.split()
 for run in runs:
  p=R/f'src/runs/{run}/config.yaml';files.append(p)
  import yaml
  cfg=yaml.safe_load(p.read_text())
  for key in ['dialog_ids','demo_drop','chainrw_rwdemos','lesson_bank','opfirst_catalog','opfirst_follow_catalog']:
   if cfg.get(key) and (R/cfg[key]).is_file():files.append(R/cfg[key])
 frozen={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files};(H/'full_manifest.json').write_text(json.dumps(frozen,indent=2))
 for ds in ['sparc','cosql']:
  status('generating_'+ds,full_train_started=True,dev_started=False)
  with (H/f'generate_{ds}.log').open('a') as f:subprocess.run([sys.executable,str(H/'generate_full.py'),ds],stdout=f,stderr=subprocess.STDOUT,check=True)
  assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==v for p,v in frozen.items())
 status('waiting_for_label_pool',full_train_started=True,dev_started=False)
 with (H.parent/'contribution_label_pool.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);status('evaluating',full_train_started=True,dev_started=False)
  with (H/'evaluate_full.log').open('a') as f:subprocess.run([sys.executable,str(H/'evaluate_full.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
 status('complete',full_train_started=True,dev_started=False)
except Exception as exc:status('failed',error=repr(exc));raise
