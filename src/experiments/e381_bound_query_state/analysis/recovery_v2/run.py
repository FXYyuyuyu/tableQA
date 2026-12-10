import datetime,hashlib,importlib.util,json,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent;H=D.parents[1];R=H.parents[2]
s=importlib.util.spec_from_file_location('e381_original_supervisor',H/'run.py');O=importlib.util.module_from_spec(s);s.loader.exec_module(O)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
 assert json.loads((D/'preflight.json').read_text())['pass_check']
 old=json.loads((H/'setup_manifest.json').read_text())['files'];assert all(digest(R/p)==v for p,v in old.items())
 subprocess.run([sys.executable,str(H/'check_services.py')],cwd=R,check=True,stdout=subprocess.DEVNULL)
 paths=list(D.glob('*.py'))+[D/'PREREG.md'];frozen={str(p.relative_to(R)):digest(p) for p in paths}
 (D/'manifest.json').write_text(json.dumps(dict(files=frozen,original_manifest_sha256=digest(H/'setup_manifest.json'),retained_dialogues_sha256=digest(H/'dialogs_sparc.jsonl')),indent=2)+'\n')
 for n in ['workflow_status.json','status_sparc.json','evaluation_status_sparc.json']:
  p=D/('original_'+n)
  if not p.exists():p.write_bytes((H/n).read_bytes())
 return frozen
if __name__=='__main__':
 try:
  frozen=check();O.write('status_sparc.json',dict(state='resuming_missing_dialogues',retained_dialogues=381,missing_dialogues=39));O.write('evaluation_status_sparc.json',dict(state='waiting_complete_generation'))
  ps=[]
  for name,path in [('generate',D/'generate.py'),('evaluate',H/'evaluate.py')]:
   log=(D/(name+'.log')).open('a');ps.append(subprocess.Popen([sys.executable,'-u',str(path),'sparc'],cwd=R,stdout=log,stderr=subprocess.STDOUT))
  while any(p.poll() is None for p in ps):
   if ps[0].poll() not in [None,0] and O.read(H/'status_sparc.json').get('state')!='failed':O.write('status_sparc.json',dict(state='failed',error='recovery generator exited; see recovery log'))
   if ps[1].poll() not in [None,0] and ps[0].poll() is None:ps[0].terminate()
   O.status('sparc_recovery_v2_running',recovery='analysis/recovery_v2',original_attempt='failed_format_contract',migration_enabled=False);time.sleep(15)
  if any(p.returncode for p in ps):raise RuntimeError('Recovery incomplete; no complete metrics')
  assert all(digest(R/p)==v for p,v in frozen.items())
  O.publish('sparc')
  subprocess.run([sys.executable,str(H/'audit.py')],cwd=R,check=True)
  O.status('complete_sparc_recovery_v2',recovery='analysis/recovery_v2',original_attempt='failed_format_contract',migration_enabled=False,automatic_deployment=False)
 except Exception as e:O.status('failed_recovery_v2',error=repr(e),migration_enabled=False);raise
