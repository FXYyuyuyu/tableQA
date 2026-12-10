#!/usr/bin/env python3
"""Two proposal tracks, own predicted histories, paired budget control."""
import copy,hashlib,json,os,re,sys,threading,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.chdir(R);sys.path.insert(0,str(R/'src'));os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
from mtsql.config import RunConfig
from mtsql.data.loader import load_dialogues
from mtsql.gen.prompt import make_prompter
from mtsql.gen.sql_guard import validate_sql
from mtsql.llm.client import LLMClient

COMMON='''Translate the CURRENT question into SQLite using the schema and dialogue.
Keep two generated interpretation tracks A/B, not a trusted previous answer. Each track must resolve the current question from the actual utterances. Prior states can be wrong. PARENT identifies which previous track this interpretation follows (A/B), or NONE for a fresh interpretation. All turns of the dialogue remain available; do not inherit unrelated filters merely because they appeared before.
Respect requested attributes and answer granularity. Do not invent schema names, values, or arbitrary row limits. A query must be complete valid SQLite; ANY/ALL quantifier syntax is unavailable. Qualify shared column names. Never copy the table names of an example into the current database.
Examples below may contain one SQL; they are references, not the current output format.
Return exactly these labels after reasoning:
A_PARENT: A, B, or NONE
A_INTENT: self-contained meaning of the current answer
A_SQL: one complete SELECT/WITH query, or NONE for a non-SQL request
B_PARENT: A, B, or NONE
B_INTENT: self-contained meaning of the current answer
B_SQL: one complete SELECT/WITH query, or NONE
SEMANTIC_DIFFERENCE: a short description, or NONE
'''
SEMANTIC='''For A, give the interpretation best supported by the language. For B, explicitly inspect the strongest genuinely different interpretation supported by the same dialogue. Locate uncertainty in entity-set scope and pronoun binding, the level of negation (no related row versus rows not matching), row versus group aggregation, or selecting extremal entities versus limiting joined records. Resolve each interpretation all the way to SQL and carry both as candidate states. A new turn may clarify either track.
B must differ in relational meaning, not aliases, formatting, or a gratuitous DISTINCT. Do not flip a clear requirement just to be different. If there is no defensible second reading, use the same supported answer and say NONE. Do not judge by whether a query returns nonempty rows; no target answers are available.'''
CONTROL='''Produce two complete, independently considered proposals for the current question. Both should follow the question and dialogue as carefully as possible. They may agree. Briefly state any difference you produce. Do not intentionally alter a clear requirement just to obtain different SQL.'''

def parse_pair(response):
    final=(response or '').split('</think>')[-1]
    def field(track,name):
        m=re.search(r'(?ims)^\s*'+track+'_'+name+r'\s*:\s*(.*?)(?=^\s*(?:[AB]_(?:PARENT|INTENT|SQL)|SEMANTIC_DIFFERENCE)\s*:|\Z)',final)
        if not m:return ''
        value=m.group(1).strip()
        if value.startswith('```'):
            value=re.sub(r'^```(?:sqlite|sql)?\s*','',value,flags=re.I)
            value=re.sub(r'\s*```$','',value)
        elif value.startswith('`') and value.endswith('`'):
            value=value[1:-1]
        return value.strip()
    result={}
    for track in ['A','B']:
        sql=field(track,'SQL');sql=sql if re.match(r'(?i)^(SELECT|WITH)\b',sql) else ''
        parent=field(track,'PARENT').strip().upper();parent=parent if parent in ['A','B','NONE'] else 'UNSPECIFIED'
        result[track]=dict(raw_sql=sql,intent=field(track,'INTENT'),parent=parent)
    return result

def carried(pair):
    text='Generated candidate states (not verified answers):\n'
    for track in ['A','B']:
        x=pair[track];text+=f"TRACK_{track} parent={x['parent']}; meaning={x['intent']}\nTRACK_{track}_SQL: {x['sql'] or 'INVALID/NO SQL'}\n"
    # The existing retriever uses this single anchor only to render examples.
    return text+'SQL: '+(pair['A']['sql'] or '')

def main():
    from transformers import AutoTokenizer
    ds=sys.argv[1];cfg=RunConfig.from_yaml(str(H/f'cfg_{ds}.yaml'))
    from mtsql.planning import transition as TR
    TR._DROP=set(json.loads((R/cfg.demo_drop).read_text()))
    tokenizer=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    raw=load_dialogues(ds,'train');ids=json.loads((R/cfg.dialog_ids).read_text());dialogs=[raw[i] for i in ids]
    client=LLMClient(cfg.model,cfg.base_url,cfg.api_key,retries=1,backoff=0,think=True);client._client=client._client.with_options(max_retries=0,timeout=300)
    prompter=make_prompter(cfg);path=H/f'dialogs_{ds}.jsonl';done={}
    if path.exists():
        for line in path.read_text().splitlines():
            d=json.loads(line);assert len(d['turns'])==len(dialogs[int(d['did'])]['interaction']);done[d['did']]=d
    lock=threading.Lock();started=time.monotonic();counts=Counter()
    for d in done.values():counts.update(d['request_counts'])
    def save(state='generating',**extra):
        data=dict(state=state,dataset=ds,total_dialogues=len(dialogs),complete_dialogues=len(done),completed_model_turns=2*sum(len(x['turns']) for x in done.values()),elapsed_seconds=round(time.monotonic()-started,1),**dict(counts),**extra)
        tmp=H/f'status_{ds}.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(H/f'status_{ds}.json')
    save()
    def one(i,d):
        db=d['database_id'];TR._TLS.exclude_db=db;TR._TLS.partition=None;TR._TLS.excl=None
        histories={'control':[],'semantic':[]};turns=[];cost=Counter()
        for j,t in enumerate(d['interaction']):
            arms={}
            for mode in ['control','semantic']:
                TR._TLS.cur_key=f'{i}|{j}'
                interaction=histories[mode]+[dict(utterance=t['utterance'])]
                messages=prompter.build(db,interaction)
                messages[0]=dict(role='system',content=COMMON+(SEMANTIC if mode=='semantic' else CONTROL))
                prompt_tokens=len(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=True))
                budget=min(cfg.max_tokens,16384-prompt_tokens-128)
                if budget<512:raise RuntimeError(f'Insufficient context budget {db}/{i}/{j}/{mode}')
                sha=hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
                response='';attempts=[]
                for attempt in range(2):
                    try:
                        cost['attempted_calls']+=1;response=client.chat(messages,max_tokens=budget)
                        if not response.strip():raise RuntimeError('empty response')
                        cost['successful_calls']+=1;break
                    except Exception as exc:attempts.append(repr(exc))
                if not response.strip():raise RuntimeError('No completed response: '+str(attempts))
                fallback=False
                if ('<think>' in response and '</think>' not in response) or not re.search(r'(?im)^\s*A_SQL\s*:',response.split('</think>')[-1]) or not re.search(r'(?im)^\s*B_SQL\s*:',response.split('</think>')[-1]):
                    cost['attempted_calls']+=1;response=client.chat(messages,max_tokens=budget,think=False)
                    if not response.strip():raise RuntimeError('empty direct fallback')
                    cost['successful_calls']+=1;cost['direct_fallbacks']+=1;fallback=True
                pair=parse_pair(response)
                for track,x in pair.items():
                    v=validate_sql(x['raw_sql'],R/f'data/sparc/database/{db}/{db}.sqlite','fk')
                    x.update(sql=v.sql,validation_error=v.error,binding_proofs=v.repairs)
                    if j==0 and x['parent'] not in ['NONE','UNSPECIFIED']:x['parent_warning']='no previous track exists'
                arms[mode]=dict(question=t['utterance'],tracks=pair,response=response,prompt_sha256=sha,prompt_tokens=prompt_tokens,max_tokens=budget,direct_fallback=fallback,attempt_errors=attempts)
                histories[mode].append(dict(utterance=t['utterance'],query=carried(pair)))
            turns.append(dict(tid=j,arms=arms))
        result=dict(did=str(i),db=db,turns=turns,request_counts=dict(cost))
        with lock:
            with path.open('a') as out:out.write(json.dumps(result,ensure_ascii=False)+'\n')
            done[str(i)]=result;counts.update(cost);save()
        print('COMPLETE_DIALOGUE',ds,i,flush=True)
    failures=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        fs={pool.submit(one,i,d):i for i,d in enumerate(dialogs) if str(i) not in done}
        for f in as_completed(fs):
            try:f.result()
            except Exception as exc:failures.append(dict(did=fs[f],error=repr(exc)));print('FAILED',ds,fs[f],repr(exc),flush=True)
    save('failed' if failures else 'complete',failures=failures)
    if failures:raise RuntimeError('Incomplete generation; no full metrics')

if __name__=='__main__':main()
