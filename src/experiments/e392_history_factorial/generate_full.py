"""Five real causal histories, seven fixed source chains, both frozen train splits."""
import copy,hashlib,json,multiprocessing,os,sqlite3,sys,time
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
sys.path[:0]=[str(H),str(R/'src')]
import smoke as M
G=M.G
RUNS={
'sparc':'e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2'.split(),
'cosql':'e326t_e055fp_lesson e326t_plan1 e326t_edit e326t_e170fix e326t_e005 e326t_a7ng e326t_chainrw'.split()}
WORK={}
def signature(sql,path):
 try:
  return M.signature(sql,path)
 except (RuntimeError, TimeoutError) as exc:
  if str(exc) not in ('signature row budget; unknown','signature timeout'):raise
 # Sort and count exact repr tuples; no digest or sampled comparison.
 deadline=time.monotonic()+60
 with __import__('contextlib').closing(sqlite3.connect(f'file:{path}?mode=ro',uri=True)) as con:
  con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
  cur=con.execute(sql);rows=Counter();total=0
  while True:
   batch=cur.fetchmany(4096)
   if not batch:break
   total+=len(batch)
   if total>5_000_000 or time.monotonic()>deadline:raise RuntimeError('expanded signature budget; unknown')
   rows.update(tuple(map(repr,r)) for r in batch)
   if len(rows)>500_000:raise RuntimeError('expanded signature unique row budget; unknown')
  cols=tuple(c[0].lower() for c in cur.description)
  if not total:return ((),cols)
  if total<=200000:return (tuple(sorted(rows.elements())),len(cols))
  return (tuple(sorted(rows.items())),len(cols),total)

def setup(ds):
 if ds in WORK:return WORK[ds]
 tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
 cfgs=[G.RunConfig.from_yaml(str(R/f'src/runs/{run}/config.yaml')) for run in RUNS[ds]]
 assert all(c.dataset==ds and c.model=='Qwen3-8B' for c in cfgs)
 prompts=[G.make_prompter(c) for c in cfgs];raw=G.load_dialogues(ds,'train');ids=json.loads((R/cfgs[0].dialog_ids).read_text());assert len(ids)==(420 if ds=='sparc' else 600)
 assert all(json.loads((R/c.dialog_ids).read_text())==ids for c in cfgs)
 dialogs=[dict(database_id=raw[i]['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in raw[i]['interaction']]) for i in ids]
 WORK[ds]=(tok,cfgs,prompts,dialogs);return WORK[ds]
class Client(M.Client):
 def chat(self,messages,max_tokens=4000,**kwargs):
  G.TR._TLS.cur_key=self.identity
  return super().chat(messages,max_tokens=max_tokens,**kwargs)
def run_one(job):
 ds,i=job;print("START",ds,i,os.getpid(),flush=True);tok,cfgs,prompts,dialogs=setup(ds);d=dialogs[i];db=d['database_id']
 clients=[]
 for k,cfg in enumerate(cfgs):
  llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+(i+k)%2}/v1','EMPTY',retries=1,backoff=0,think=cfg.think)
  llm._client=llm._client.with_options(max_retries=0,timeout=300)
  client=Client(llm,tok,str(i),{},{});client.valid_seed={};clients.append(client)
 drops={c.demo_drop for c in cfgs};assert len(drops)==1
 drop=drops.pop();G.TR._DROP=set(json.loads((R/drop).read_text())) if drop else set()
 states={m:[G.DialogueState(dialog_id=str(i),db_id=db) for _ in range(7)] for m in M.MODES};winners={m:[] for m in M.MODES};last={m:(None,0,[None]*7) for m in M.MODES};turns=[]
 with ThreadPoolExecutor(7) as executor:
  for j in range(len(d['interaction'])):
   arms={}
   for m in M.MODES:
    ws,votes,sigs=last[m];traces=[]
    def generate_slot(k):
     cfg,p,c=cfgs[k],prompts[k],clients[k]
     G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None;part=cfg.retrieval_partition;G.TR._TLS.partition=tuple(map(int,part.split('/'))) if part else None;G.TR._TLS.excl=None
     c.cfg_think=cfg.think;c.identity=f'{ds}:{i}:{j}:{m}:{k}';c.last=[]
     state=states[m][k];old,changed=M.intervene(state,m,winners[m],ws,k,votes,ws is not None and sigs[k]==sigs[ws]);history=[dict(sql=t.pred_sql,text=t.carried_text) for t in state.commits]
     tr=G._run_turn(cfg,c,p,state,i,d,j);tr.pop('gold',None);new=state.commits[-1];state.commits=old+[new]
     assert tr['response'].strip() and len(state.commits)==j+1
     tr.update(requests=copy.deepcopy(c.last),history_intervened=changed,source_slot=k,effective_cfg_think=cfg.think,history_input_sha256=hashlib.sha256(json.dumps(history,ensure_ascii=False,sort_keys=True).encode()).hexdigest())
     return tr
    traces=list(executor.map(generate_slot,range(7)))
    ss=[signature(s.commits[-1].pred_sql,R/f'data/{ds}/database/{db}/{db}.sqlite') for s in states[m]];groups={}
    for k,s in enumerate(ss):
     if s is not None:groups.setdefault(s,[]).append(k)
    if groups:
     win=max(groups.values(),key=lambda v:(len(v),-min(v)));ws=min(win);v=len(win);winners[m].append(copy.deepcopy(states[m][ws].commits[-1]))
    else:ws=None;v=0;winners[m].append(copy.deepcopy(states[m][0].commits[-1]))
    last[m]=(ws,v,ss);arms[m]=dict(chains=traces,winner=ws,votes=v)
   if j==0:
    for k in range(7):assert len({arms[m]['chains'][k]['response'] for m in M.MODES})==1
   turns.append(dict(tid=j,arms=arms))
 from collections import Counter
 counts=Counter()
 for client in clients:counts.update(client.counts)
 return dict(dataset=ds,did=str(i),db=db,turns=turns,counts=dict(counts))
def main():
 ds=sys.argv[1];total=420 if ds=='sparc' else 600;path=H/f'dialogs_{ds}.jsonl';done={}
 if path.exists():
  for line in path.read_text().splitlines():
   d=json.loads(line);assert d['did'] not in done;done[d['did']]=d
 def status(state,**kw):
  data=dict(state=state,dataset=ds,complete_dialogues=len(done),total_dialogues=total,complete_turns=sum(len(d['turns']) for d in done.values()),counts={k:sum(d['counts'].get(k,0) for d in done.values()) for k in ['successful_calls','shared_calls','direct_fallbacks']},**kw)
  p=H/f'generation_status_{ds}.tmp';p.write_text(json.dumps(data,indent=2));p.replace(H/f'generation_status_{ds}.json')
 status('generating')
 with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn')) as pool:
  fs={pool.submit(run_one,(ds,i)):i for i in range(total) if str(i) not in done}
  for f in as_completed(fs):
   try:d=f.result()
   except Exception as exc:
    status('failed',error=repr(exc),did=fs[f])
    for pending in fs:pending.cancel()
    raise
   with path.open('a') as out:out.write(json.dumps(d,ensure_ascii=False)+'\n')
   done[d['did']]=d;status('generating');print('DONE',ds,d['did'],len(done),flush=True)
 assert len(done)==total;status('complete')
if __name__=='__main__':main()
