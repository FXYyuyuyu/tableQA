import hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];os.chdir(R)
os.environ.update(PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def status(state,**kw):(H/'workflow_status.json').write_text(json.dumps(dict(state=state,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),**kw),indent=2))
try:
 assert json.loads((H.parent/'e388_role_validation_audit/report.json').read_text())['continue_full_train'] is False
 assert json.loads((H/'generation_preflight.json').read_text())['pass_replay']
 files=[H/'generate.py',H/'cfg_sparc.yaml',H/'case_map.json',H/'evaluate.py',H.parent/'e386_state_causality/variants.py',H.parent/'e385_grounded_state/grounding.py',H.parent/'e381_bound_query_state/bank_rw.jsonl',H.parent/'e379_first_joint/bank_first.jsonl']
 frozen={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 (H/'frozen_manifest.json').write_text(json.dumps(frozen,indent=2))
 for script,state in [('check_services.py','checking_services'),('generate.py','generating'),('evaluate.py','evaluating')]:
  status(state)
  with (H/(script[:-3]+'.log')).open('a') as f:subprocess.run([sys.executable,str(H/script)],stdout=f,stderr=subprocess.STDOUT,check=True)
  assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==v for p,v in frozen.items())
 status('complete')
except Exception as exc:status('failed',error=repr(exc));raise
