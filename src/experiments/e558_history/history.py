"""Recompute every six-slot history donor and reuse only prefix-identical cached nodes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json,copy,hashlib,os,threading
H=Path(__file__).resolve().parent; E=H.parent;OLD=E/'e396_dev_history'
ds=sys.argv[1]
os.environ['MTSQL_VALUE_SNAP_POLICY']='legacy'
sys.path.insert(0,str(E/'e363_parser_integrity'))
import legacy_parser
sys.path.insert(0,str(OLD))
from generate import gen,stream_transport,make_prompters,ROOT
G=gen.G
G._run_turn.__globals__['structured_postprocess']=legacy_parser.structured_postprocess
from mtsql.common import db_path
from mtsql.gen.shape_fix import fix
from mtsql.schema.value_index import build_value_map,snap_literals
def extract(response,db,cfg):
    sql=legacy_parser.structured_postprocess(response,db_path(ds,db,testsuite=True))
    sql=snap_literals(sql,build_value_map(db_path(ds,db)))
    return fix(sql) if sql and cfg.chain_shape_fix else sql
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
original=[]
for run in audit['runs'][:6]:
    original.append({(int(x['dialog_id']),x['turn_id']):{k:x[k] for k in ('db_id','question','pred_sql','response','sql_state')} for x in map(json.loads,open(ROOT/'src/runs'/run['run']/'traces.jsonl'))})
port=8017 if ds=='sparc' else 8018
def fingerprint(hist):
    return hashlib.sha256(json.dumps([dict(sql=c.pred_sql,text=c.carried_text) for c in hist],ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def slot(did,j,db,d,k,hist,records):
    hs=fingerprint(hist)
    r=original[k][did,j]
    assert r['question']==d['interaction'][j]['utterance'] and db==r['db_id']
    prefix=[original[k][did,u] for u in range(j)]
    if all(c.pred_sql==v['pred_sql'] and c.carried_text==v['response'] for c,v in zip(hist,prefix)):
        return dict(r,source_slot=k,reuse='main',history_input_sha256=hs)
    for a in ('independent','shared_all','six'):
        r=records[a]['chains'][k]
        assert r['question']==d['interaction'][j]['utterance'] and r['source_slot']==k
        if hs==r['history_input_sha256']:
            return dict(r,reuse=a,pred_sql=extract(r['response'],db,cfgs[k]))
    if os.environ.get("CACHED_ONLY"): raise LookupError("uncached prefix")
    cfg=cfgs[k]
    if not hasattr(tls,'llm'):
        tls.llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{port}/v1','EMPTY',retries=1,backoff=0,think=True)
        tls.llm._client=tls.llm._client.with_options(max_retries=0,timeout=900)
    c=gen.Client(tls.llm,tok,str(did),{},{});c.valid_seed={};c.cfg_think=cfg.think;c.identity=f'{ds}:{did}:{j}:six:{k}'
    G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
    G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
    G.TR._TLS.excl=None
    state=G.DialogueState(dialog_id=str(did),db_id=db);state.commits=copy.deepcopy(hist)
    tr=G._run_turn(cfg,c,prompts[k],state,did,d,j)
    tr.pop('gold',None)
    assert (tr['pred_sql'] or '')==(extract(tr['response'],db,cfg) or '')
    return dict(tr,requests=c.last,history_input_sha256=hs,source_slot=k,reuse='new')
def dialogue(i):
    p=dest/f'{i}.json'
    if os.environ.get("ONLY_DID") and i!=int(os.environ["ONLY_DID"]):return
    if p.exists():return
    a=read(OLD/ds/p.name);db=a['db']
    d=dict(database_id=db,interaction=[dict(utterance=t['utterance'],query='') for t in raw[i]['interaction']])
    assert db==raw[i]['database_id'] and len(a['turns'])==len(d['interaction'])
    six=read(E/'e556_supplement/shared'/ds/p.name)
    hist=[];private=[[]for _ in range(6)];winner=None;turns=[]
    for j,t in enumerate(a['turns']):
        fs=[workers.submit(slot,i,j,db,d,k,hist if winner is not None else private[k],dict(t['arms'],six=six[j])) for k in range(6)]
        chains=[f.result() for f in fs]
        sigs={}
        for k,r in enumerate(chains):
            private[k].append(TurnCommit(j,r['question'],r['pred_sql'],r['response'],r['sql_state']))
            if j+1==len(a["turns"]):continue  # no outgoing edge after the final prediction
            s=gen.signature(r['pred_sql'],ROOT/f'data/{ds}/database/{db}/{db}.sqlite')
            if s is not None:sigs.setdefault(s,[]).append(k)
        win=max(sigs.values(),key=lambda v:(len(v),-min(v)),default=[])
        winner=win[0] if win else None
        hist.append(private[winner or 0][-1])
        turns.append(dict(tid=j,winner=winner,votes=len(win),chains=chains))
    tmp=p.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(turns));tmp.replace(p)
with ThreadPoolExecutor(18) as workers,ThreadPoolExecutor(10) as pool:
    for k,f in enumerate(as_completed([pool.submit(dialogue,i) for i in range(len(raw))])):
        try: f.result()
        except LookupError as exc:
            if str(exc)!="uncached prefix":raise
        if k%10==0:print(ds,k+1,flush=True)
