import hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];os.chdir(R)
os.environ.update(PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def status(state,**kw):(H/'workflow_status.json').write_text(json.dumps(dict(state=state,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),**kw),indent=2))
try:
 files=['generate.py','compiler.py','evaluate_panel.py','panel_inputs.jsonl','panel_pairs.json','PREREG_PANEL.md'];frozen={f:hashlib.sha256((H/f).read_bytes()).hexdigest() for f in files};(H/'panel_manifest.json').write_text(json.dumps(frozen,indent=2))
 for script in ['check_services.py','generate.py','evaluate_panel.py']:
  status(script)
  with (H/(script[:-3]+'.log')).open('a') as f:subprocess.run([sys.executable,str(H/script)],stdout=f,stderr=subprocess.STDOUT,check=True)
  assert all(hashlib.sha256((H/f).read_bytes()).hexdigest()==v for f,v in frozen.items())
 status('complete')
except Exception as exc:status('failed',error=repr(exc));raise
