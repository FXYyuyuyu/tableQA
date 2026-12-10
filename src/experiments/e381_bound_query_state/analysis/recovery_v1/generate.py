"""Recovery r1: describe invalid JSON component precisely; unchanged initial prompts."""
import copy,hashlib,json,sys,threading,types
from pathlib import Path
D=Path(__file__).resolve().parent;H=D.parents[1]
M=types.ModuleType('e381_recovery_gen');M.__file__=str(H/'generate.py');sys.modules[M.__name__]=M
original=(H/'generate.py').read_text()
needle="raise ValueError('Incorrect component '+key)"
replacement="raise ValueError('Incorrect component '+key+'; required keys='+str(sorted(required))+'; missing keys='+str(sorted(required-set(v)))+'; extra keys='+str(sorted(set(v)-required))+'; actual field types='+str({k:type(z).__name__ for k,z in v.items()})+'; bindings must be an array of strings and all other fields strings. evidence must be a verbatim user quote, or an empty string if unavailable.' if isinstance(v,dict) else 'Incorrect component '+key+': expected object, got '+type(v).__name__)"
assert original.count(needle)==1
exec(compile(original.replace(needle,replacement),str(H/'generate.py'),'exec'),M.__dict__)
lock=threading.Lock()
class LoggedClient(M.Client):
 def plan(self,messages):
  value=super().plan(messages)
  with lock:
   with (D/'planning_responses.jsonl').open('a') as f:f.write(json.dumps(dict(did=self.did,tid=self.tid,arm=self.mode,prompt_sha256=self.last[-1]['prompt_sha256'],raw=value),ensure_ascii=False)+'\n')
  return value
M.N.M.ArmClient=LoggedClient
if __name__=='__main__':M.N.M.main()
