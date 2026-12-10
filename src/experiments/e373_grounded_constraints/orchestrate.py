"""S exploration -> prospective CoSQL lock -> optional unchanged full dev."""
import datetime,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
from zoneinfo import ZoneInfo
H=Path(__file__).resolve().parent;R=H.parents[2]

def read(p):
 try:return json.loads(p.read_text())
 except (OSError,json.JSONDecodeError):return {}
def write(name,value):
 p=H/(name+'.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');p.replace(H/name)
def status(state,**extra):write('workflow_status.json',dict(state=state,updated_at=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),generation={ds:read(H/f'status_{ds}.json') for ds in ['sparc','cosql']},evaluation={ds:read(H/f'evaluation_status_{ds}.json') for ds in ['sparc','cosql']},**extra))
def snapshot():
 paths=list(H.glob('*.py'))+list(H.glob('bank*.json*'))+list(H.glob('cfg_*.yaml'))+list(H.glob('pool_input_*.jsonl'))+[H/'PREREG.md',H/'relevance_cache.json',H/'resource_review.json',H/'base_bank_reviewed.jsonl',H/'demo_drop_union.json']+[R/x for x in ['src/experiments/e370_clause_contrast/generate.py','src/experiments/e350_normalized_history/evaluate.py','src/experiments/e350_normalized_history/bounded_match.py','src/experiments/e364_semantic_beam/stream_transport.py','src/experiments/e364_semantic_beam/result_identity.py','src/mtsql/gen/parser.py','src/mtsql/gen/sql_guard.py','src/mtsql/gen/structured.py','src/mtsql/pipeline/runner.py','src/mtsql/planning/transition.py']]
 return {str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
def table(lines,title,rows):
 lines+=['','## '+title,'','|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|','|---|---:|---:|---:|---:|---:|---:|']
 for name,m in rows:lines.append('|'+name+'|'+'|'.join(f'{m[k][j]:.4f}' for j in ['qm','im'] for k in ['em','ts','ex'])+'|')
def publish(ds):
 report=read(H/f'report_{ds}.json');lines=['# e373 '+ds+' train完整结果','','这是冻结选择代理，不是完整dev。CoSQL前瞻锁定不代表此前未接触CoSQL历史数据。']
 for protocol,d in report['datasets'][ds].items():
  table(lines,ds+' train '+protocol+' 单候选',[(a,m) for a,m in d['chains'].items()]);table(lines,ds+' train '+protocol+' 实际add8',[('原七链',d['baseline'])]+[(a,v['metrics']) for a,v in d['pools'].items()]);table(lines,ds+' train '+protocol+' 七复制对照',[('P'+str(v['slot']),v['metrics']) for v in d['copies']['add8']])
 lines+=['','固定门：'+json.dumps(report['candidate_gates'],ensure_ascii=False),'','覆盖、相关性、错同答和轮段损益见report_'+ds+'.json；未知标签未当作模型错误。']
 (H/f'RESULTS_{ds.upper()}_TRAIN.md').write_text('\n'.join(lines)+'\n');return report

def stage(ds):
 children=[]
 for filename in ['generate.py','evaluate.py']:
  f=(H/f'{ds}_{filename[:-3]}.log').open('a');children.append(subprocess.Popen([sys.executable,'-u',str(H/filename),ds],cwd=R,stdout=f,stderr=subprocess.STDOUT,start_new_session=True))
 while any(p.poll() is None for p in children):
  if children[0].poll() not in [None,0]:write(f'status_{ds}.json',dict(state='failed',error='Generation process exited '+str(children[0].returncode)))
  status(ds+'_running');time.sleep(15)
 if any(p.returncode for p in children):raise RuntimeError(ds+' stage failed; no complete new score')
 assert read(H/f'evaluation_status_{ds}.json').get('state')=='complete';return publish(ds)

def record_final(state,selected=None):
 status(state,selected_arm=selected,automatic_deployment=False)
 note='e373 '+state+'；S选定臂='+str(selected)+'。完整单候选与实际入池六项见src/experiments/e373_grounded_constraints/RESULTS_*_TRAIN.md，实时结局见workflow_status.json；不自动部署，e370原门FAIL保留。'
 for name in ['EXPERIMENT_LOG.md','STATUS_AND_PLAN.md','RESEARCH_LEDGER.md','PROJECT_SUMMARY.md']:
  p=R/'docs'/name;s=p.read_text();mark='e373自动验收结局'
  if mark not in s:
   i=s.find('\n');p.write_text(s[:i+1]+'\n> **'+mark+'**：'+note+'\n'+s[i+1:])
 memory=Path('/home/fxy/.claude/projects/-data-fxy-workspace-text2sql-multiturn-GPT/memory');(memory/'e373-auto-complete.md').write_text('# e373自动验收\n\n'+note+'\n');p=memory/'MEMORY.md';s=p.read_text()
 if 'e373-auto-complete.md' not in s:p.write_text('- [e373自动验收](e373-auto-complete.md) — '+state+'，先读完整结果与锁定验证\n'+s)
 with (H/'README.md').open('a') as f:f.write('\n\n自动验收结局：'+note+'\n')

def main():
 assert read(H/'preflight.json').get('complete');frozen=snapshot();write('setup_manifest.json',dict(files=frozen,cosql_new_results_seen=False))
 s=stage('sparc');selected=s['recommended_arm']
 if selected is None:record_final('complete_sparc_gate_failed');return
 assert snapshot()==frozen,'Code/resources changed before prospective CoSQL lock'
 write('selection_lock.json',dict(selected_arm=selected,position='add8',files=frozen,selection_dataset='sparc_train',cosql_new_generation_started=False,cosql_historical_data_previously_seen=True,sparc_gate=s['candidate_gates'][selected]));status('cosql_locked',selected_arm=selected)
 c=stage('cosql');passed=c['candidate_gates'][selected]['pass_gate'];write('report_joint.json',dict(selected_arm=selected,position='add8',sparc=s['candidate_gates'][selected],cosql=c['candidate_gates'][selected],same_method_both=bool(passed),dev_run=bool(passed)))
 if not passed:record_final('complete_cosql_gate_failed',selected);return
 assert snapshot()==frozen,'Code/resources changed after selection lock'
 status('dev_running',selected_arm=selected)
 with (H/'dev.log').open('a') as f:subprocess.run([sys.executable,'-u',str(H/'dev.py'),selected],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 record_final('complete_with_dev',selected)
if __name__=='__main__':
 try:main()
 except Exception as exc:status('failed',error=repr(exc));raise
