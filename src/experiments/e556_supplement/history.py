"""Recompute every six-slot history donor and reuse only prefix-identical cached nodes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json,copy,hashlib,os,threading
H=Path(__file__).resolve().parent; E=H.parent;OLD=E/'e396_dev_history'
ds=sys.argv[1]
sys.path.insert(0,str(OLD))
from generate import gen,stream_transport,make_prompters,ROOT
G=gen.G
from mtsql.state.dialogue import TurnCommit
stream_transport.H=H
dest=H/'shared'/ds;dest.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())
audit=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]
cfgs=[G.RunConfig.from_yaml(str(ROOT/'src/runs'/r['run']/'config.yaml')) for r in audit['runs'][:6]]
assert all(not c.demo_drop and c.model=='Qwen3-8B' for c in cfgs)
raw=G.load_dialogues(ds,'dev')
tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
prompts=make_prompters(cfgs)
G.TR._DROP=set()
tls=threading.local()
def slot(did,j,db,d,k,hist,records):
    hs=hashlib.sha256(json.dumps([dict(sql=c.pred_sql,text=c.carried_text) for c in hist],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    for a in ('independent','shared_all'):
        r=records[a]['chains'][k]
        assert r['question']==d['interaction'][j]['utterance'] and r['source_slot']==k
        if hs==r['history_input_sha256']:
            return dict(r,reuse=a)
    cfg=cfgs[k]
    if not hasattr(tls,'llm'):
        tls.llm=G.StreamingClient('Qwen3-8B','http://127.0.0.1:8017/v1','EMPTY',retries=1,backoff=0,think=True)
        tls.llm._client=tls.llm._client.with_options(max_retries=0,timeout=900)
    c=gen.Client(tls.llm,tok,str(did),{},{});c.valid_seed={};c.cfg_think=cfg.think;c.identity=f'{ds}:{did}:{j}:six:{k}'
    G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
    G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
    G.TR._TLS.excl=None
    state=G.DialogueState(dialog_id=str(did),db_id=db);state.commits=copy.deepcopy(hist)
    tr=G._run_turn(cfg,c,prompts[k],state,did,d,j)
    tr.pop('gold',None)
    return dict(tr,requests=c.last,history_input_sha256=hs,source_slot=k,reuse='new')
def dialogue(i):
    p=dest/f'{i}.json'
    if p.exists():return
    a=read(OLD/ds/p.name);db=a['db']
    d=dict(database_id=db,interaction=[dict(utterance=t['utterance'],query='') for t in raw[i]['interaction']])
    assert db==raw[i]['database_id'] and len(a['turns'])==len(d['interaction'])
    hist=[];private=[[]for _ in range(6)];winner=None;turns=[]
    for j,t in enumerate(a['turns']):
        fs=[workers.submit(slot,i,j,db,d,k,hist if winner is not None else private[k],t['arms']) for k in range(6)]
        chains=[f.result() for f in fs]
        sigs={}
        for k,r in enumerate(chains):
            private[k].append(TurnCommit(j,r['question'],r['pred_sql'],r['response'],r['sql_state']))
            s=gen.signature(r['pred_sql'],ROOT/f'data/{ds}/database/{db}/{db}.sqlite')
            if s is not None:sigs.setdefault(s,[]).append(k)
        win=max(sigs.values(),key=lambda v:(len(v),-min(v)),default=[])
        winner=win[0] if win else None
        hist.append(private[winner or 0][-1])
        turns.append(dict(tid=j,winner=winner,votes=len(win),chains=chains))
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(turns));tmp.replace(p)
with ThreadPoolExecutor(18) as workers,ThreadPoolExecutor(10) as pool:
    for k,f in enumerate(as_completed([pool.submit(dialogue,i) for i in range(len(raw))])):
        f.result()
        if k%10==0:print(ds,k+1,flush=True)
