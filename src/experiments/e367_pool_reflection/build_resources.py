"""Freeze blind evidence, then paired single/pool reference-guided reflections."""
import hashlib,json,os,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost',E364_TRANSPORT_LOG=str(H),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
sys.path[:0]=[str(R/'src'),str(R/'src/experiments/e364_semantic_beam')]
from stream_transport import StreamingClient
from mtsql.planning.transition import _TLS
import sqlglot
THINK=False
OUTPUT_TOKENS=1000
SKIP_UNSUPPORTED_REFERENCE=False

BLIND='''Review language support of anonymous proposed SQLite queries. None is designated as a reference; popularity is unavailable and is not evidence. Use only the actual questions and schema. Prior SQL proposals are untrusted. Identify all defensible queries, conflicting interpretations, and unsupported requirements. Do not assume that one proposal must be correct. Return only JSON: {"supported_ids":["Q1"],"required_constraints":["short requirement with exact utterance quote"],"ambiguities":["specific unresolved meaning"],"reason":"brief grounded explanation"}. Keep under 250 words.'''
REFLECT='''Analyze a training text-to-SQL error using the questions, schema, proposed SQL and a benchmark reference. The reference can be wrong or ambiguous. Do not invent a rationale for it, do not infer requirements from SQL shape, and do not force a shared error if candidates fail differently. Refer to the utterances as the source of meaning, not a count of votes. Return only JSON with fields:
status: SUPPORTED_ERROR, REFERENCE_CONFLICT, AMBIGUOUS, NO_ERROR, or NO_COMMON_CAUSE;
family: scope, negation, aggregation, extremum, relation, value_binding, schema_binding, projection_convention, or other;
mistake: what the proposal(s) actually get wrong;
cause: structural reasoning failure, with scope of applicability;
evidence: array of exact quotes from current/earlier questions;
reference_support: why the reference is supported, or the precise conflict;
applies_when: a condition recognizable without gold, including when to abstain;
lesson: short transferable lesson without source table/column/value names.
Only SUPPORTED_ERROR yields a potential resource. Annotation conventions belong in projection_convention, not in a fabricated semantic rule. Maximum 300 words.'''

def parse(text):
    text=text.split('</think>')[-1].strip();a=text.find('{');b=text.rfind('}')
    return json.loads(text[a:b+1])

def display(sql):
    try:return sqlglot.parse_one(sql,read='sqlite').sql(dialect='sqlite')
    except Exception:return sql

def prompts(case,stage):
    context='\n'.join(f'Q{i+1}: {q}' for i,q in enumerate(case['previous_questions'])) or '(first turn)'
    base=f"Schema:\n{case['schema']}\n\nEarlier questions:\n{context}\n\nCurrent question: {case['q']}\n"
    if stage=='blind':
        sqls=list(dict.fromkeys(display(s) for s in case['sqls']+[case['gold']] if s))
        sqls.sort(key=lambda s:hashlib.sha256((case['case_id']+s).encode()).hexdigest())
        mapping={f'Q{i+1}':s for i,s in enumerate(sqls)}
        return [dict(role='system',content=BLIND),dict(role='user',content=base+'\nAnonymous proposals:\n'+json.dumps(mapping,ensure_ascii=False))],mapping
    if stage=='single':pool=[dict(id='P',sql=case['winner'])]
    else:pool=[dict(id=f'P{i}',sql=s) for i,s in enumerate(case['sqls'])]
    prior=list(dict.fromkeys(case['previous_pool']))
    user=base+'\nUntrusted previous-turn SQL proposals (not correct history):\n'+json.dumps(prior,ensure_ascii=False)+'\nCurrent proposed SQL:\n'+json.dumps(pool,ensure_ascii=False)+'\nBenchmark reference, to be critically checked:\n'+display(case['gold'])
    return [dict(role='system',content=REFLECT),dict(role='user',content=user)],{}

def main():
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    cases=[json.loads(l) for l in (H/'source_cases.jsonl').read_text().splitlines()]
    output=H/'resource_drafts.jsonl';done={}
    if output.exists():
        for line in output.read_text().splitlines():
            x=json.loads(line);done[x['case_id']]=x
    checkpoints={}
    cp=H/'resource_stage_checkpoints.jsonl'
    if cp.exists():
        raw=cp.read_text();lines=raw.splitlines()
        if raw and not raw.endswith('\n'):lines=lines[:-1]
        for line in lines:
            x=json.loads(line);checkpoints[(x['case_id'],x['stage'])]=x['value']
    clients=[]
    for port in [8017,8018]:
        c=StreamingClient('Qwen3-8B',f'http://127.0.0.1:{port}/v1','DUMMY',retries=1,backoff=0,think=THINK);c._client=c._client.with_options(max_retries=0,timeout=300);clients.append(c)
    lock=threading.Lock();started=time.monotonic();failures=[];gpu_slots=[threading.BoundedSemaphore(8) for _ in clients]
    def status(state='building_pilot'):
        data=dict(state=state,total_cases=len(cases),complete_cases=len(done),failed_cases=failures,elapsed_seconds=round(time.monotonic()-started,1),performance_inspected=False)
        p=H/'workflow_status.tmp';p.write_text(json.dumps(data,indent=2)+'\n');p.replace(H/'workflow_status.json')
    status()
    def one(pair):
        i,case=pair;result=dict(case_id=case['case_id'],stages={})
        # The blind response is committed before revealing the reference role.
        for stage in ['blind','single','pool']:
            messages,mapping=prompts(case,stage);tokens=len(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=THINK));budget=OUTPUT_TOKENS
            if tokens+budget+128>16384:raise RuntimeError('Resource prompt exceeds context, no silent truncation')
            prompt_hash=hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            frozen=checkpoints.get((case['case_id'],stage))
            if frozen is not None:
                assert frozen['prompt_sha256']==prompt_hash,'Cannot reuse a changed prompt checkpoint'
                result['stages'][stage]=frozen
                continue
            _TLS.cur_key=case['case_id']+'|'+stage;response=None;errors=[]
            for attempt in range(2):
                try:
                    with gpu_slots[i%2]:response=clients[i%2].chat(messages,max_tokens=budget,think=THINK)
                    break
                except Exception as exc:errors.append(repr(exc))
            if response is None:raise RuntimeError('No completed resource response '+str(errors))
            fallback=False;initial_hash=None
            if THINK and '<think>' in response and '</think>' not in response:
                initial_hash=hashlib.sha256(response.encode()).hexdigest();fallback=True
                with gpu_slots[i%2]:response=clients[i%2].chat(messages,max_tokens=1000,think=False)
            try:parsed=parse(response);parse_error=None
            except Exception as exc:parsed={};parse_error=repr(exc)
            result['stages'][stage]=dict(response=response,parsed=parsed,parse_error=parse_error,prompt_sha256=prompt_hash,prompt_tokens=tokens,max_tokens=budget,errors=errors,anonymous_mapping=mapping,think=THINK,direct_fallback=fallback,initial_response_sha256=initial_hash)
            with lock:
                with (H/'resource_stage_checkpoints.jsonl').open('a') as f:f.write(json.dumps(dict(case_id=case['case_id'],stage=stage,value=result['stages'][stage]),ensure_ascii=False)+'\n')
            if stage=='blind' and SKIP_UNSUPPORTED_REFERENCE:
                reference=display(case['gold']);ids=[k for k,s in mapping.items() if s==reference]
                supported=parsed.get('supported_ids',[])
                if not any(k in supported for k in ids):
                    result['triage_skip']='Anonymous audit did not support reference; not a gold-error certificate';break
        with lock:
            with output.open('a') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
            done[case['case_id']]=result;status()
        print('COMPLETE_RESOURCE_CASE',case['case_id'],flush=True)
    with ThreadPoolExecutor(16) as pool:
        fs={pool.submit(one,(i,c)):c['case_id'] for i,c in enumerate(cases) if c['case_id'] not in done}
        for f in as_completed(fs):
            try:f.result()
            except Exception as exc:failures.append(dict(case_id=fs[f],error=repr(exc)));print('FAILED_CASE',fs[f],repr(exc),flush=True)
    status('pilot_failed' if failures else 'pilot_complete_waiting_review')
    if failures:raise RuntimeError('Resource pilot incomplete')

if __name__=='__main__':main()
