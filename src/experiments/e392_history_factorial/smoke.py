import copy,hashlib,importlib.util,json,os,sqlite3,sys,time
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R/'src'),str(H)]
from history import MODES,intervene
sp=importlib.util.spec_from_file_location('transport_base',H.parent/'e384_first_scope/generate.py');G=importlib.util.module_from_spec(sp);sys.modules[sp.name]=G;sp.loader.exec_module(G)
import stream_transport
stream_transport.H=H
RUNS='e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2'.split()
class Client(G.Client):
 def __init__(self,*args):super().__init__(*args);self.cache={};self.mode='history';self.plan_text=None
 def chat(self,messages,max_tokens=4000,**kwargs):
  legacy_kwargs=copy.deepcopy(kwargs)
  kwargs.setdefault('think',self.cfg_think)
  n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)));budget=min(max_tokens,16384-n-128);key=G.request_key(messages,budget,kwargs)
  legacy=G.request_key(messages,budget,legacy_kwargs)
  if key not in self.cache and legacy in self.valid_seed and (self.cfg_think or legacy_kwargs.get('think') is False):
   self.cache[key]=self.valid_seed[legacy];self.counts['valid_old_requests_reused']+=1
  if key in self.cache:
   self.counts['shared_calls']+=1;self.last.append(dict(prompt_sha256=key,shared=True));return self.cache[key]
  out=self.call(messages,max_tokens,kwargs,'sql');self.cache[key]=out;return out

def signature(sql,path):
 if not sql:return None
 con=sqlite3.connect(f'file:{path}?mode=ro',uri=True);start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>10),10000)
 try:
  cur=con.execute(sql);rows=cur.fetchmany(200001)
  if len(rows)>200000:raise RuntimeError('signature row budget; unknown')
  cols=tuple(c[0].lower() for c in cur.description)
  return (tuple(sorted(tuple(map(repr,r)) for r in rows)),len(cols)) if rows else ((),cols)
 except sqlite3.Error as exc:
  if 'interrupt' in str(exc).lower():raise TimeoutError('signature timeout')
  return None
 finally:con.close()
def main():
 tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
 cfgs=[G.RunConfig.from_yaml(str(R/f'src/runs/{run}/config.yaml')) for run in RUNS];prompts=[G.make_prompter(c) for c in cfgs]
 assert all(c.dataset=='sparc' for c in cfgs)
 raw=G.load_dialogues('sparc','train');ids=json.loads((R/cfgs[0].dialog_ids).read_text());assert len(ids)==420
 manifest={run:hashlib.sha256((R/f'src/runs/{run}/config.yaml').read_bytes()).hexdigest() for run in RUNS};(H/'source_configs.json').write_text(json.dumps(manifest,indent=2))
 out=[]
 for i in range(3):
  src=raw[ids[i]];d=dict(database_id=src['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in src['interaction']]);db=d['database_id'];G.TR._TLS.exclude_db=db;G.TR._TLS.partition=None;G.TR._TLS.excl=None
  llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+i%2}/v1','EMPTY',retries=1,backoff=0,think=True);llm._client=llm._client.with_options(max_retries=0,timeout=300)
  c=Client(llm,tok,str(i),{},{});c.valid_seed=json.loads((H/'valid_request_seed.json').read_text()).get(str(i),{});states={m:[G.DialogueState(dialog_id=str(i),db_id=db) for _ in RUNS] for m in MODES};winners={m:[] for m in MODES};last={m:(None,0,[None]*7) for m in MODES};turns=[]
  for j in range(len(d['interaction'])):
   arms={}
   for m in MODES:
    ws,votes,sigs=last[m];traces=[];changed=[]
    for k,(cfg,p) in enumerate(zip(cfgs,prompts)):
     c.cfg_think=cfg.think
     G.TR._DROP=set(json.loads((R/cfg.demo_drop).read_text())) if cfg.demo_drop else set()
     state=states[m][k];old,did=intervene(state,m,winners[m],ws,k,votes,ws is not None and sigs[k]==sigs[ws]);c.last=[]
     tr=G._run_turn(cfg,c,p,state,i,d,j);tr.pop('gold',None);new=state.commits[-1];state.commits=old+[new];tr.update(requests=copy.deepcopy(c.last),history_intervened=did);traces.append(tr);changed.append(did)
    ss=[signature(s.commits[-1].pred_sql,R/f'data/sparc/database/{db}/{db}.sqlite') for s in states[m]];groups={}
    for k,s in enumerate(ss):
     if s is not None:groups.setdefault(s,[]).append(k)
    if groups:
     win=max(groups.values(),key=lambda v:(len(v),-min(v)));ws=min(win);v=len(win);winners[m].append(copy.deepcopy(states[m][ws].commits[-1]))
    else:ws=None;v=0;winners[m].append(copy.deepcopy(states[m][0].commits[-1]))
    last[m]=(ws,v,ss);arms[m]=dict(chains=traces,winner=ws,votes=v)
   if j==0:
    for k in range(7):assert len({arms[m]['chains'][k]['response'] for m in MODES})==1
   turns.append(dict(tid=j,arms=arms))
  out.append(dict(did=str(i),db=db,turns=turns,counts=dict(c.counts)));(H/'smoke_outputs.json').write_text(json.dumps(out,ensure_ascii=False))
  print('DONE smoke',i,flush=True)
 (H/'smoke_status.json').write_text(json.dumps(dict(state='complete',dialogues=3,pass_first_turn_identity=True,no_accuracy_claim=True,per_chain_think_fixed=True)))
if __name__=='__main__':main()
