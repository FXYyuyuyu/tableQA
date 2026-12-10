import datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def read(n):
 try:return json.loads((H/n).read_text())
 except (OSError,ValueError):return {}
def status(state,**kw):
 p=H/'workflow_status.tmp';p.write_text(json.dumps(dict(state=state,updated_at=datetime.datetime.now().astimezone().isoformat(),generation=read('status_sparc.json'),evaluation=read('evaluation_status.json'),**kw),indent=2)+'\n');p.replace(H/'workflow_status.json')
def snapshot():
 files=list(H.glob('*.py'))+[H/'cfg_sparc.yaml',H/'PREREG.md',H/'preflight.json',H/'smoke.json',H/'engine_identity.json',H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json',H.parent/'e383_baseline_interface/train_report.json',H.parent/'e379_first_joint/dialogs_sparc.jsonl']
 files+=[R/p for p in ['src/mtsql/gen/paradigms.py','src/mtsql/gen/parser.py','src/mtsql/gen/output_envelope.py','src/mtsql/schema/value_index.py','src/mtsql/schema/scoped_values.py','src/mtsql/pipeline/runner.py','src/mtsql/pipeline/trace.py','src/experiments/e381_bound_query_state/bank_rw.jsonl','src/experiments/e381_bound_query_state/demo_drop_union.json','src/experiments/e340_error_targeted/ids_sptr_all.json','src/experiments/e364_semantic_beam/stream_transport.py','src/experiments/e350_normalized_history/evaluate.py','src/experiments/e357_contract_select/selector.py']]
 return {str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
def main():
 assert read('preflight.json').get('pass_check') and read('smoke.json').get('pass_check')
 assert json.loads((H.parent/'e383_baseline_interface/dev/status.json').read_text())['state']=='complete'
 frozen=snapshot();mp=H/'setup_manifest.json'
 if mp.exists():assert json.loads(mp.read_text())['files']==frozen,'Frozen experiment changed'
 else:mp.write_text(json.dumps(dict(files=frozen),indent=2)+'\n')
 for stage in ['generate','evaluate']:
  status(stage+'_running')
  with (H/(stage+'.log')).open('a') as log:
   p=subprocess.Popen([sys.executable,'-u',str(H/(stage+'.py'))],cwd=R,stdout=log,stderr=subprocess.STDOUT)
   while p.poll() is None:status(stage+'_running');time.sleep(10)
   if p.returncode:raise RuntimeError(stage+' failed; no incomplete score')
  assert snapshot()==frozen,'Experiment inputs changed'
 status('complete_first_screen',automatic_migration=False,full_history_started=False,review_required=read('report.json').get('candidate_gate'))
if __name__=='__main__':
 try:main()
 except Exception as exc:status('failed',error=repr(exc));raise
