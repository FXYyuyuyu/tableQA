"""First-turn-only resource interventions in two different generation paradigms."""
import copy,hashlib,json,sys,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=R/'src/experiments/e376_chainrw_retrieval'
N=types.ModuleType('first_joint_engine');N.__file__=str(H/'engine.py');sys.modules[N.__name__]=N
s=(P/'generate.py').read_text().replace("MODES=['lex_control','semantic_rw']","MODES=['p0_control','p0_first','p6_control','p6_first']").replace("if tls.rw_mode=='lex_control':","if True:")
exec(compile(s,str(P/'generate.py'),'exec'),N.__dict__)
ds=sys.argv[1];cfg6=N.M.RunConfig.from_yaml(str(H/f'cfg_p6_{ds}.yaml'))
bank=list(map(json.loads,(H/'bank_first.jsonl').read_text().splitlines()));review=json.loads((H/'first_resource_review.json').read_text())
for name,digest in review['files'].items():assert hashlib.sha256((H/name).read_bytes()).hexdigest()==digest
vectors=N.encoder.encode([x['q'] for x in bank],normalize_embeddings=True,show_progress_bar=False)
def retrieve(db,q):
 with N.embedding_lock:v=N.encoder.encode([q],normalize_embeddings=True,show_progress_bar=False)[0]
 scores=vectors@v;rank=sorted([i for i,x in enumerate(bank) if x['db']!=db],key=lambda i:(-float(scores[i]),bank[i]['case_id']))
 a=rank[0];b=next(i for i in rank if bank[i]['db']!=bank[a]['db']);return [bank[a],bank[b]]
class Client(N.Client):
 def chat(self,messages,max_tokens=4000,**kwargs):
  messages=copy.deepcopy(messages);case=None
  if self.tid==0 and self.mode.endswith('_first'):
   target=self.teacher[self.did,self.tid];case=retrieve(target['db'],target['q'])[0 if self.mode.startswith('p0') else 1]
   messages[-1]['content']+='\nAdditional example from a DIFFERENT database. Use its question-to-schema mapping only when relevant; do not copy identifiers or literal values to the current database.\n'+json.dumps(dict(schema=case['schema'],question=case['q'],sql=case['gold']),ensure_ascii=False)+'\n'
  value=super().chat(messages,max_tokens=max_tokens,**kwargs)
  self.last[-1]['first_example_id']=case['case_id'] if case else None;self.last[-1]['first_example_db']=case['db'] if case else None
  return value
original_run=N.M._run_turn
def run_turn(cfg,client,prompter,state,did,d,j):
 return original_run(cfg6 if client.mode.startswith('p6') else cfg,client,prompter,state,did,d,j)
N.M._run_turn=run_turn;N.M.ArmClient=Client
if __name__=='__main__':N.M.main()
