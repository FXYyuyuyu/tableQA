"""Recovery r2: preserve absent provenance as empty/unknown; never invent quotes."""
import copy,hashlib,json,sys,threading,types
from pathlib import Path
D=Path(__file__).resolve().parent;H=D.parents[1]
M=types.ModuleType('e381_recovery_gen');M.__file__=str(H/'generate.py');sys.modules[M.__name__]=M
original=(H/'generate.py').read_text()
needle="raise ValueError('Incorrect component '+key)"
replacement="raise ValueError('Incorrect component '+key+'; required keys='+str(sorted(required))+'; missing keys='+str(sorted(required-set(v)))+'; extra keys='+str(sorted(set(v)-required))+'; actual field types='+str({k:type(z).__name__ for k,z in v.items()})+'; bindings must be an array of strings and all other fields strings. evidence must be a verbatim user quote, or an empty string if unavailable.' if isinstance(v,dict) else 'Incorrect component '+key+': expected object, got '+type(v).__name__)"
assert original.count(needle)==1
def normalise_missing_evidence(x):
 if isinstance(x,dict):
  for key in ['relations','filters','outputs','grouping','ordering']:
   if isinstance(x.get(key),list):
    for c in x[key]:
     if isinstance(c,dict) and 'evidence' not in c:c['evidence']=''
 return x
source=original.replace(needle,replacement)
assert source.count('x=json.loads(text)')==1
source=source.replace('x=json.loads(text)','x=json.loads(text)\n if bound:x=_normalise_missing_evidence(x)')
needle2="    if c['evidence'] and not any(c['evidence'] in t for t in user_texts):"
assert source.count(needle2)==1
source=source.replace(needle2,"    if not c['evidence']:quote_issues.append(f'{k}[{i}]: no user quotation supplied; verify this requirement from the current and earlier user questions')\n"+needle2)
exec(compile(source,str(H/'generate.py'),'exec'),M.__dict__)
M._normalise_missing_evidence=normalise_missing_evidence
lock=threading.Lock()
class LoggedClient(M.Client):
 def plan(self,messages):
  value=super().plan(messages)
  with lock:
   with (D/'planning_responses.jsonl').open('a') as f:f.write(json.dumps(dict(did=self.did,tid=self.tid,arm=self.mode,prompt_sha256=self.last[-1]['prompt_sha256'],raw=value),ensure_ascii=False)+'\n')
  return value
M.N.M.ArmClient=LoggedClient
if __name__=='__main__':M.N.M.main()
