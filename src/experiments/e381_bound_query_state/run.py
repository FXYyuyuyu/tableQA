"""Bounded stage supervisor; no new candidate without engine/preflight checks."""
import datetime,hashlib,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
local_http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def write(name,x):
 p=H/(name+'.tmp');p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');p.replace(H/name)
def status(state,**kw):write('workflow_status.json',dict(state=state,updated_at=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),generation={d:read(H/f'status_{d}.json') for d in ['sparc','cosql']},evaluation={d:read(H/f'evaluation_status_{d}.json') for d in ['sparc','cosql']},**kw))
def snapshot():
 paths=list(H.glob('*.py'))+list(H.glob('bank*.json*'))+list(H.glob('cfg_*.yaml'))+[H/'bank_vectors.npy',H/'PREREG.md',H/'demo_drop_union.json']
 paths += [R/'src/experiments/e376_chainrw_retrieval/generate.py',H/'resource_audit.json',H/'pool_input_sparc.jsonl',H.parent/'e379_first_joint/dialogs_sparc.jsonl',R/'src/experiments/e340_error_targeted/ids_sptr_all.json']
 paths += [R/p for p in ['src/experiments/e370_clause_contrast/generate.py','src/experiments/e350_normalized_history/evaluate.py','src/mtsql/gen/paradigms.py','src/mtsql/gen/parser.py','src/mtsql/gen/sql_guard.py','src/mtsql/pipeline/runner.py','src/mtsql/planning/transition.py']]
 return {str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
def publish(ds):
 r=read(H/f'report_{ds}.json');lines=[f'# e381 {ds} train：冻结选择代理（非 dev）','']
 for protocol,d in r['datasets'][ds].items():
  lines += ['## '+protocol,'','|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|','|---|---:|---:|---:|---:|---:|---:|']
  rows=[('原七链',d['baseline'])]+[(a+' 单链',m) for a,m in d['chains'].items()]+[(a,v['metrics']) for a,v in d['pools'].items()]
  for name,m in rows:lines.append('|'+name+'|'+'|'.join(f'{m[k][j]:.4f}' for j in ['qm','im'] for k in ['em','ts','ex'])+'|')
  lines += ['','覆盖与相关性：'+json.dumps({a:{k:m[k] for k in ['new_covered_turns','mean_error_phi','mean_wrong_same_given_both_wrong_pct']} for a,m in d['chains'].items()},ensure_ascii=False),'']
 lines += ['','首轮/追问分层与联合替换：'+json.dumps({p:{n:v.get('slices') for n,v in d['pools'].items() if v.get('slices')} for p,d in r['datasets'][ds].items()},ensure_ascii=False),json.dumps(r['candidate_gates'],ensure_ascii=False)]
 (H/f'RESULTS_{ds.upper()}_TRAIN.md').write_text('\n'.join(lines)+'\n');return r
def stage(ds):
 ps=[]
 for name in ['generate','evaluate']:
  log=(H/f'{ds}_{name}.log').open('a');ps.append(subprocess.Popen([sys.executable,'-u',str(H/(name+'.py')),ds],cwd=R,stdout=log,stderr=subprocess.STDOUT))
 while any(p.poll() is None for p in ps):
  if ps[0].poll() not in [None,0]:write(f'status_{ds}.json',dict(state='failed',error='generation process failed'))
  if ps[1].poll() not in [None,0] and ps[0].poll() is None:ps[0].terminate()
  status(ds+'_running');time.sleep(15)
 if any(p.returncode for p in ps):raise RuntimeError(ds+' stage process failure')
 return publish(ds)
def main():
 status('waiting_resources_and_services')
 for _ in range(180):
  ready=(H/'resource_audit.json').exists()
  for port in [8017,8018]:
   try:
    with local_http.open(f'http://127.0.0.1:{port}/v1/models',timeout=2) as f:ready=ready and 'Qwen3-8B' in f.read().decode()
   except OSError:ready=False
  if ready:break
  time.sleep(10)
 else:raise RuntimeError('Resources/services not ready within 30 minutes')
 status('checking_existing_calibrated_services')
 with (H/'engine_identity.log').open('w') as log:
  subprocess.run([sys.executable,'-u',str(H/'check_services.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=30,check=True)
 with (H/'preflight.log').open('w') as log:
  subprocess.run([sys.executable,'-u',str(H/'preflight.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=600,check=True)
 assert read(H/'evaluator_preflight.json').get('pass_check') and read(H/'smoke.json').get('protocol_pass')
 frozen=snapshot();write('setup_manifest.json',dict(files=frozen))
 s=stage('sparc')
 assert snapshot()==frozen
 with (H/'first39_audit.log').open('w') as log:
  subprocess.run([sys.executable,'-u',str(H/'audit.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
 status('complete_sparc_research_only',candidate_gate=s['candidate_gates'],migration_enabled=False,automatic_deployment=False)

if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=repr(e));raise
