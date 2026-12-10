import datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def read(n):
 try:return json.loads((H/n).read_text())
 except (OSError,ValueError):return {}
def status(state,**kw):
 p=H/'workflow_status.tmp';p.write_text(json.dumps(dict(state=state,updated_at=datetime.datetime.now().astimezone().isoformat(),generation=read('status_sparc.json'),evaluation=read('evaluation_status_sparc.json'),**kw),indent=2)+'\n');p.replace(H/'workflow_status.json')
def snapshot():
 files=list(H.glob('*.py'))+[H/'cfg_sparc.yaml',H/'PREREG.md',H/'preflight.json',H/'smoke.json',H/'evaluator_preflight.json',H/'engine_identity.json',H/'PREREG.md']
 files+=[R/p for p in ['src/mtsql/gen/paradigms.py','src/mtsql/gen/parser.py','src/mtsql/gen/output_envelope.py','src/mtsql/schema/value_index.py','src/mtsql/schema/scoped_values.py','src/mtsql/pipeline/runner.py','src/mtsql/pipeline/trace.py','src/experiments/e381_bound_query_state/bank_rw.jsonl','src/experiments/e381_bound_query_state/demo_drop_union.json','src/experiments/e340_error_targeted/ids_sptr_all.json','src/experiments/e364_semantic_beam/stream_transport.py','src/experiments/e350_normalized_history/evaluate.py','src/experiments/e357_contract_select/selector.py','src/experiments/e384_first_scope/generate.py','src/experiments/e379_first_joint/dialogs_sparc.jsonl','src/experiments/e379_first_joint/bank_first.jsonl','src/experiments/e379_first_joint/first_resource_review.json','src/experiments/e383_baseline_interface/pool_sparc_scoped_values.json','src/experiments/e385_grounded_state/grounding.py','src/experiments/e385_grounded_state/dialogs_sparc.jsonl','src/experiments/e385_grounded_state/report_sparc.json','src/experiments/e386_state_causality/variants.py','src/experiments/e386_state_causality/dialogs_sparc.jsonl','src/experiments/e386_state_causality/report_sparc.json']]
 return {str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
def publish():
 r=read('report_sparc.json');d=r['datasets']['sparc']['normal'];lines=['# e387 SParC train 完整自历史：冻结选择代理','', '420段1233轮；单链与实际add8六指标。无CoSQL/dev运行。','', '|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|','|---|---:|---:|---:|---:|---:|---:|']
 rows=[('七链基线',d['baseline'])]+[(a+' 单链',m) for a,m in d['chains'].items()]+[(a,m['metrics']) for a,m in d['pools'].items()]+[('复制P6',d['copies']['add8'][0]['metrics'])]
 for name,m in rows:lines.append('|'+name+'|'+'|'.join(f'{m[k][z]:.4f}' for z in ['qm','im'] for k in ['em','ts','ex'])+'|')
 lines+=['','新增覆盖与实际入选：'+json.dumps({a:dict(new_covered=m['novel_cases'],selected=d['pools'][a+'_add8']['selected_novel']) for a,m in d['chains'].items()},ensure_ascii=False),'','主门：'+json.dumps(r['candidate_gates'],ensure_ascii=False),'','正向覆盖即使主门失败也保留为后续研究资源，语义审核前不能当已证实新能力。闭集角色判定、弃权/引用检查与e381五条跟踪见report_sparc.json。']
 (H/'RESULTS_SPARC_TRAIN.md').write_text('\n'.join(lines)+'\n')
def main():
 assert all(read(n).get('pass_check') for n in ['preflight.json','smoke.json','evaluator_preflight.json'])
 frozen=snapshot();mp=H/'setup_manifest.json'
 if mp.exists():assert json.loads(mp.read_text())['files']==frozen
 else:mp.write_text(json.dumps(dict(files=frozen),indent=2)+'\n')
 procs=[]
 for stage in ['generate','evaluate']:
  log=(H/(stage+'.log')).open('a');procs.append(subprocess.Popen([sys.executable,'-u',str(H/(stage+'.py')),'sparc'],cwd=R,stdout=log,stderr=subprocess.STDOUT))
 while any(p.poll() is None for p in procs):
  status('sparc_full_history_running')
  if any(p.poll() not in [None,0] for p in procs):
   for p in procs:
    if p.poll() is None:p.terminate()
   raise RuntimeError('Generation/evaluation failed; no incomplete metrics')
  time.sleep(10)
 assert all(p.returncode==0 for p in procs);assert snapshot()==frozen;publish();status('complete_sparc_research_only',candidate_gates=read('report_sparc.json')['candidate_gates'],automatic_migration=False,automatic_deployment=False)
if __name__=='__main__':
 try:main()
 except Exception as exc:status('failed',error=repr(exc));raise
