"""Four clause-example arms, current unlabelled pool, separate predicted histories."""
import copy,hashlib,json,os,re,sys,threading,time
from collections import Counter
from functools import lru_cache
import sqlglot
from sqlglot import exp
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
H=Path(os.environ.get('REFLECTION_EXPERIMENT_DIR',str(Path(__file__).resolve().parent)));R=H.parents[2]
os.environ.update(E364_TRANSPORT_LOG=str(H),NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',MTSQL_PARSER_POLICY='fk')
sys.path[:0]=[str(R/'src'),str(R/'src/experiments/e364_semantic_beam')]
from stream_transport import StreamingClient
from mtsql.config import RunConfig
from mtsql.data.loader import load_dialogues
from mtsql.gen.prompt import make_prompter
from mtsql.pipeline.runner import _run_turn
from mtsql.state.dialogue import DialogueState
MODES=['pool_plain','positive_only','single_contrast','pool_contrast']
STOP=set('a an the is are was were do does did can could would should me please show list tell give get what which who how of in on at to for from and or by all those these their them it this that have has had'.split())

class InfrastructureFailure(Exception):pass
def tokens(text):return set(re.findall(r'[a-z0-9_]+',text.lower()))-STOP
@lru_cache(maxsize=30000)
def operation_signature(sql):
    try:
        tree=sqlglot.parse_one(sql or '',read='sqlite')
        if tree is None:return None
        scopes=list(tree.find_all(exp.Select))
        return (tree.key,len(scopes),tuple(sorted({type(n).__name__ for n in tree.find_all(exp.AggFunc)})),any(s.args.get('group') for s in scopes),any(s.args.get('order') for s in scopes),any(s.args.get('limit') for s in scopes))
    except Exception:return None

def retrieve(cases,db,questions,current,sqls):
    q=tokens(' '.join(questions[-1:])+' '+current)-{'name','names','id','ids','number','many'}
    signatures={operation_signature(s) for s in sqls};signatures.discard(None);scored=[]
    for x in cases:
        if x['db']==db or bool(x['prev_q'])!=bool(questions):continue
        if operation_signature(x['retrieval_sql']) not in signatures:continue
        v=tokens(' '.join(x['prev_q'][-1:])+' '+x['q'])-{'name','names','id','ids','number','many'}
        if not q&v:continue
        scored.append((len(q&v)/max(1,len(q|v)),x['case_id'],x))
    return max(scored,key=lambda p:(p[0],p[1]))[2] if scored else None

def lesson_block(x):
    if x.get('rendered_example'):return x['rendered_example']
    return '\nDifferent-database diagnostic example (transfer the reasoning, never its identifiers):\n'+json.dumps(dict(earlier_questions=x['prev_q'],question=x['q'],mistake=x['mistake'],applies_when=x['applies_when'],lesson=x['lesson'],reference_sql=x['gold']),ensure_ascii=False)+'\n'

class ArmClient:
    def __init__(self,client,tokenizer,teacher,banks):
        self.client=client;self.tokenizer=tokenizer;self.teacher=teacher;self.banks=banks;self.cache={};self.counts=Counter();self.last=[];self.mode=None;self.did=None;self.tid=None;self.previous=[]
    def chat(self,messages,max_tokens=6000,**kwargs):
        target=self.teacher[(self.did,self.tid)];messages=copy.deepcopy(messages)
        extra='\nUnverified proposals for the CURRENT question from seven system configurations. They can share a mistake. Resolve the question from its language and schema; keep a correct proposal or produce a better SQL. Agreement alone is not evidence. Return one normal final SQL, not two interpretations.\n'+json.dumps([dict(id=f'P{k}',sql=s) for k,s in enumerate(target['sqls'])],ensure_ascii=False)+'\n'
        entry=None
        if self.mode!='pool_plain':
            entry=retrieve(self.banks[self.mode],target['db'],self.previous,target['q'],target['sqls'])
            if entry:extra+=lesson_block(entry)
        messages[-1]['content']+=extra
        n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=True));budget=min(max_tokens,16384-n-128)
        if budget<512:raise InfrastructureFailure('Insufficient context budget; no truncated schema or guessed candidate')
        key=hashlib.sha256(json.dumps([messages,budget,kwargs],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            response,origin=self.cache[key];self.counts['shared_calls']+=1;self.last.append(dict(prompt_sha256=key,shared_from=origin,resource_case=entry['case_id'] if entry else None));return response
        response='';errors=[]
        for _ in range(2):
            self.counts['attempted_calls']+=1
            try:
                response=self.client.chat(messages,max_tokens=budget,**kwargs)
                if not response.strip():raise RuntimeError('empty completed response')
                self.counts['successful_calls']+=1;break
            except Exception as exc:errors.append(repr(exc))
        if not response.strip():raise InfrastructureFailure('No completed model response '+str(errors))
        final=response.split('</think>')[-1];fallback=False
        if ('<think>' in response and '</think>' not in response) or not re.search(r'\b(?:SELECT|WITH)\b',final,re.I):
            self.counts['attempted_calls']+=1
            response=self.client.chat(messages,max_tokens=budget,think=False)
            if not response.strip():raise InfrastructureFailure('Empty direct fallback')
            self.counts['successful_calls']+=1;self.counts['direct_fallbacks']+=1;fallback=True
        self.cache[key]=(response,self.mode)
        self.last.append(dict(prompt_sha256=key,prompt_tokens=n,max_tokens=budget,shared_from=None,resource_case=entry['case_id'] if entry else None,direct_fallback=fallback,attempt_errors=errors))
        return response

def main():
    from transformers import AutoTokenizer
    from mtsql.planning import transition as TR
    ds=sys.argv[1];cfg=RunConfig.from_yaml(str(H/f'cfg_{ds}.yaml'));TR._DROP=set(json.loads((R/cfg.demo_drop).read_text()))
    manifest=json.loads((H/'bank_manifest.json').read_text());assert manifest['approved']
    for name,digest in manifest['files'].items():assert hashlib.sha256((H/name).read_bytes()).hexdigest()==digest,'Resource version changed'
    banks={}
    for mode,name in [('positive_only','bank_positive.jsonl'),('single_contrast','bank_single.jsonl'),('pool_contrast','bank_pool.jsonl')]:
        p=H/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['files'][name];banks[mode]=list(map(json.loads,p.read_text().splitlines()))
    assert [x['case_id'] for x in banks['single_contrast']]==[x['case_id'] for x in banks['pool_contrast']]
    rows=list(map(json.loads,(H/f'pool_input_{ds}.jsonl').read_text().splitlines()));teacher={(str(t['did']),int(t['tid'])):t for t in rows};assert all(set(t)=={'did','tid','db','q','sqls'} for t in rows)
    raw=load_dialogues(ds,cfg.split);original=[raw[i] for i in json.loads((R/cfg.dialog_ids).read_text())] if cfg.split=='train' else raw
    dialogs=[dict(database_id=d['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in d['interaction']]) for d in original]
    tokenizer=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True);client=StreamingClient(cfg.model,cfg.base_url,cfg.api_key,retries=1,backoff=0,think=True);client._client=client._client.with_options(max_retries=0,timeout=300);prompter=make_prompter(cfg)
    path=H/f'dialogs_{ds}.jsonl';done={}
    if path.exists():
        for line in path.read_text().splitlines():
            x=json.loads(line);assert len(x['turns'])==len(dialogs[int(x['did'])]['interaction']);done[x['did']]=x
    lock=threading.Lock();started=time.monotonic();counts=Counter()
    for d in done.values():counts.update(d['request_counts'])
    def save(state='generating',**extra):
        value=dict(state=state,dataset=ds,total_dialogues=len(dialogs),complete_dialogues=len(done),completed_chain_turns=len(MODES)*sum(len(x['turns']) for x in done.values()),elapsed_seconds=round(time.monotonic()-started,2),**dict(counts),**extra)
        p=H/f'status_{ds}.tmp';p.write_text(json.dumps(value,indent=2)+'\n');p.replace(H/f'status_{ds}.json')
    save()
    def one(i,d):
        db=d['database_id'];TR._TLS.exclude_db=db;TR._TLS.partition=None;TR._TLS.excl=None
        paired=ArmClient(client,tokenizer,teacher,banks);paired.did=str(i);states={m:DialogueState(dialog_id=str(i),db_id=db) for m in MODES};turns=[]
        for j,t in enumerate(d['interaction']):
            target=teacher[(str(i),j)];assert target['db']==db and target['q']==t['utterance'];paired.tid=j;paired.previous=[x['utterance'] for x in d['interaction'][:j]];arms={}
            for mode in MODES:
                paired.mode=mode;paired.last=[];trace=_run_turn(cfg,paired,prompter,states[mode],i,d,j)
                trace.pop('gold',None);assert trace['response'].strip()
                trace.update(requests=copy.deepcopy(paired.last),history_carried=states[mode].commits[-1].carried_text,committed_sql=states[mode].commits[-1].pred_sql);arms[mode]=trace
            turns.append(dict(tid=j,arms=arms))
        result=dict(did=str(i),db=db,turns=turns,request_counts=dict(paired.counts))
        with lock:
            with path.open('a') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
            done[str(i)]=result;counts.update(paired.counts);save()
        print('COMPLETE_DIALOGUE',ds,i,flush=True)
    failures=[]
    with ThreadPoolExecutor(8) as pool:
        fs={pool.submit(one,i,d):i for i,d in enumerate(dialogs) if str(i) not in done}
        for f in as_completed(fs):
            try:f.result()
            except Exception as exc:failures.append(dict(did=fs[f],error=repr(exc)));print('FAILED',ds,fs[f],repr(exc),flush=True)
    save('failed' if failures else 'complete',failures=failures)
    if failures:raise RuntimeError('Incomplete generation; no full score')

if __name__=='__main__':main()
