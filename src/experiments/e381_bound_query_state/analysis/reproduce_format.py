import importlib.util,json,sys,copy
from pathlib import Path
H=Path(__file__).resolve().parents[1];sys.argv=['diagnose','sparc'];sp=importlib.util.spec_from_file_location('e381_diagnostic_gen',H/'generate.py');G=importlib.util.module_from_spec(sp);sys.modules[sp.name]=G;sp.loader.exec_module(G)
M=G.N.M
from transformers import AutoTokenizer
cfg=M.RunConfig.from_yaml(str(H/'cfg_sparc.yaml'));pr=M.make_prompter(cfg);tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True);raw=M.load_dialogues('sparc','train');ids=json.loads((G.R/cfg.dialog_ids).read_text());i=3;d=raw[ids[i]];safe=dict(database_id=d['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in d['interaction']]);c=G.Client(None,tok,{},{});c.did=str(i);states={a:M.DialogueState(dialog_id=str(i),db_id=d['database_id']) for a in M.MODES}
G.N.tls.exclude_db=d['database_id'];G.N.tls.partition=None;G.N.tls.excl=None
parse=G.parse_state
records=[]
def wrapped(raw,bound):
 try:return parse(raw,bound)
 except (ValueError,TypeError) as e:
  records.append(dict(did=i,tid=c.tid,arm=c.mode,error=str(e),raw=raw));(H/'analysis/format_failure_reproduction.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n');raise
G.parse_state=wrapped
for j,t in enumerate(safe['interaction']):
 c.tid=j;c.previous=[x['utterance'] for x in safe['interaction'][:j]]
 for a in M.MODES:
  c.mode=a;c.last=[];G.N.tls.rw_mode=a;G.N.tls.rw_demos=[]
  M._run_turn(cfg,c,pr,states[a],i,safe,j)
