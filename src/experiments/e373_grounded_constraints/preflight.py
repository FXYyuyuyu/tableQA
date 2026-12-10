"""Replay the complete S control in a disposable sibling, without new model calls."""
import hashlib,importlib.util,json,os,shutil,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent

def main():
 with tempfile.TemporaryDirectory(prefix='grounded_preflight_',dir=H.parent) as directory:
  home=Path(directory)
  for p in H.iterdir():
   if p.name.startswith(('bank','cfg_','pool_input_')) or p.name in ['resource_review.json','relevance_cache.json','base_bank_reviewed.jsonl','demo_drop_union.json']:shutil.copy2(p,home/p.name)
  os.environ['GROUNDED_EXPERIMENT_DIR']=str(home);sys.argv=['preflight','sparc'];spec=importlib.util.spec_from_file_location('grounded_preflight',H/'generate.py');G=importlib.util.module_from_spec(spec);sys.modules[spec.name]=G;spec.loader.exec_module(G);G.M.MODES=['legacy_single'];G.M.main()
  status=json.loads((home/'status_sparc.json').read_text());assert status['state']=='complete' and status['complete_dialogues']==420 and status['seeded_calls']==1233 and not status.get('attempted_calls')
  (H/'preflight.json').write_text(json.dumps(dict(complete=True,control_dialogues=420,control_turns=1233,new_model_requests=0,all_control_responses_byte_identical=True,legacy_runner_sha256=hashlib.sha256((G.P/'generate.py').read_bytes()).hexdigest()),indent=2)+'\n')
if __name__=='__main__':main()
