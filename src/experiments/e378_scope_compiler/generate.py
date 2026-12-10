"""Factorial own-history generation; all arms use the same lexical retrieval."""
import copy,hashlib,json,sys,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=R/'src/experiments/e376_chainrw_retrieval'
N=types.ModuleType('e378_engine');N.__file__=str(H/'engine.py');sys.modules[N.__name__]=N
s=(P/'generate.py').read_text().replace("MODES=['lex_control','semantic_rw']","MODES=['lex_control','history_only','scope_only','scope_history']").replace("if tls.rw_mode=='lex_control':","if True:")
exec(compile(s,str(P/'generate.py'),'exec'),N.__dict__)
SCOPE='''
Before completing the two output lines, derive the CURRENT query from the language rather than copying a SQL shape:
1. Separate the requested output from the population being discussed. Resolve references to an entity, a group, or a previous measure; identify which restrictions still qualify that population and which the user actually replaces, cancels, or leaves by changing topic. Do not treat a previously generated SQL as proof of a restriction.
2. Make the self-contained question preserve the requested measure, grouping unit, relationship qualification, and additions or replacements to the output. Do not compress a request for a measure for each entity into a count of entities. Do not retain or drop an output merely because it appeared in an example.
3. Compile each relation at its intended scope: a qualifying related row is an existence witness, absence means no such witness, and two required kinds may need different rows. Bind grouping to the requested entity or category, not automatically to names or IDs.
4. Map descriptions and literals using schema and supplied evidence. Never replace a description by a guessed identifier/code learned from another example. Determine the population before computing its requested measure; repeated equal measure values still belong to different entities, so do not deduplicate those values before an average or sum without an explicit request.
Check that both the rewritten question and final SQL express these same decisions. Keep the original two-line SELF-CONTAINED / SQL output format.
'''
seed={};expected={}
ds=sys.argv[1];split=N.M.RunConfig.from_yaml(str(H/f'cfg_{ds}.yaml')).split
if split=='train':
 for d in map(json.loads,(P/f'dialogs_{ds}.jsonl').read_text().splitlines()) if (P/f'dialogs_{ds}.jsonl').exists() else []:
  seed[d['did']]={r['prompt_sha256']:(t['arms']['lex_control']['response'],'e376_final_output') for t in d['turns'] for r in t['arms']['lex_control']['requests']}
  expected[d['did']]={t['tid']:t['arms']['lex_control']['response'] for t in d['turns']}
Base=N.Client
class Client(Base):
 def __init__(self,*args):super().__init__(*args);self.seeded=False
 def chat(self,messages,max_tokens=4000,**kwargs):
  if not self.seeded:self.cache.update(seed.get(self.did,{}));self.seeded=True
  messages=copy.deepcopy(messages)
  if self.tid>0:
   if self.mode in ['scope_only','scope_history']:messages[0]['content']+=SCOPE
   if self.mode in ['history_only','scope_history']:
    messages[0]['content']+='\nFor this variant the earlier USER QUESTIONS are also supplied. Use their wording to check the previous self-contained question and predicted SQL; those generated texts may have lost or invented scope. Later user replacements/cancellations override older restrictions.\n'
    messages[-1]['content']+='\nEarlier user questions in chronological order (not SQL answers):\n'+json.dumps(self.previous,ensure_ascii=False)+'\n'
  if self.mode=='lex_control' and ds=='sparc' and split=='train':
   n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)));budget=min(max_tokens,16384-n-128)
   key=hashlib.sha256(json.dumps([messages,budget,kwargs],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
   if key not in self.cache:raise N.M.InfrastructureFailure('Frozen lexical prompt mismatch; cannot silently resample control')
  response=super().chat(messages,max_tokens=max_tokens,**kwargs)
  if self.mode=='lex_control' and ds=='sparc' and split=='train':assert response==expected[self.did][self.tid]
  return response
N.M.ArmClient=Client
if __name__=='__main__':N.M.main()
