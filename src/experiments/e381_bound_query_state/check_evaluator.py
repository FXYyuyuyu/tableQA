"""Confirm modified reporting/selection retains the complete frozen P6 control scores."""
import importlib.util,json,pickle,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;sys.argv=['check','sparc'];sp=importlib.util.spec_from_file_location('e381_eval_check',H/'evaluate.py');E=importlib.util.module_from_spec(sp);sys.modules[sp.name]=E;sp.loader.exec_module(E)
P=H.parent/'e379_first_joint';old=json.loads((P/'report_sparc.json').read_text())['datasets']['sparc']['normal']
with tempfile.TemporaryDirectory(prefix='e381_evaluator_') as tmp:
 E.H=Path(tmp);rows=[]
 for d in map(json.loads,(P/'dialogs_sparc.jsonl').read_text().splitlines()):
  rows.append(dict(did=d['did'],db=d['db'],turns=[dict(tid=t['tid'],arms={a:t['arms']['p6_control'] for a in E.MODES}) for t in d['turns']]))
 (E.H/'dialogs_sparc.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in rows))
 report=E.aggregate({'sparc':E.E.load_frozen()['sparc']},pickle.loads((P/'candidate_cache.pkl').read_bytes()),pickle.loads((P/'em_cache.pkl').read_bytes()))
 d=report['datasets']['sparc']['normal']
 for k in ['em','ts','ex']:
  for j in ['qm','im']:
   assert abs(d['baseline'][k][j]-old['baseline'][k][j])<1e-10
   assert abs(d['pools']['p6_control_add8']['metrics'][k][j]-old['pools']['p6_control_add8']['metrics'][k][j])<1e-10
 assert not report['candidate_gates']['bound_state']['pass_gate']
 (H/'evaluator_preflight.json').write_text(json.dumps(dict(pass_check=True,full_baseline_and_p6_six_metrics_identical=True,identical_candidate_cannot_pass_main_gate=True),indent=2)+'\n')
 print('PASS complete frozen baseline and P6 add8 six-metric reproduction')
