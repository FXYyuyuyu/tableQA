#!/usr/bin/env python3
"""Three fully generated paired histories; no labels/gold in runtime dialogues."""
import copy,hashlib,json,os,re,sys,threading,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
os.chdir(ROOT);os.environ.update(NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(ROOT/'src'))
from mtsql.config import RunConfig
from mtsql.data.loader import load_dialogues
from mtsql.gen.prompt import make_prompter
from mtsql.llm.client import LLMClient
from mtsql.pipeline.runner import _run_turn
from mtsql.state.dialogue import DialogueState
from mtsql.state.sql_state import extract


def replace_sql(text,sql):
    matches=list(re.finditer(r'(?im)^\s*SQL\s*:\s*.*$',text or ''))
    if matches:
        m=matches[-1];return text[:m.start()]+'SQL: '+sql+text[m.end():]
    return (text or '')+'\nSQL: '+sql


class FeedbackState(DialogueState):
    teacher=None
    def commit(self,turn_id,utterance,pred_sql,carried_text,sql_state=None):
        picked=self.teacher[turn_id]
        return super().commit(turn_id,utterance,picked,replace_sql(carried_text,picked),extract(picked))


class PairedClient:
    def __init__(self,client):self.client=client;self.cache={};self.stats=Counter();self.last=[]
    def chat(self,messages,max_tokens=4000,**kwargs):
        key=hashlib.sha256(json.dumps([messages,max_tokens,kwargs],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if key in self.cache:
            self.stats['shared_calls']+=1;self.last.append(dict(prompt_sha256=key,shared=True));return self.cache[key]
        response='';last=None
        for attempt in range(2):
            try:
                response=self.client.chat(messages,max_tokens=max_tokens,**kwargs)
                if not response.strip():raise RuntimeError('empty content')
                break
            except Exception as exc:last=exc
        if not response.strip():raise RuntimeError(f'LLM failed: {last}')
        self.stats['actual_calls']+=1;fallback=False
        # Explicit bounded fallback for think exhaustion, not a silent empty SQL.
        final=response.split('</think>')[-1] if '</think>' in response else response
        if (response.lstrip().startswith('<think>') and '</think>' not in response) or not re.search(r'\b(?:SELECT|WITH)\b',final,re.I):
            extra={k:v for k,v in kwargs.items() if k!='think'}
            response=self.client.chat(messages,max_tokens=max_tokens,think=False,**extra)
            if not response.strip():raise RuntimeError('empty direct fallback')
            response='GENERATION_DIRECT_FALLBACK\n'+response;fallback=True
            self.stats['actual_calls']+=1;self.stats['direct_fallbacks']+=1
        self.cache[key]=response;self.last.append(dict(prompt_sha256=key,shared=False,direct_fallback=fallback))
        return response


def main():
    ds=sys.argv[1];cfg=RunConfig.from_yaml(str(HERE/f'cfg_{ds}.yaml'))
    feedback=json.loads((HERE/f'feedback_{ds}.json').read_text());teachers={}
    for t in feedback:teachers.setdefault(t['did'],[]).append(t)
    raw=load_dialogues(ds,'train');ids=json.loads((ROOT/cfg.dialog_ids).read_text());original=[raw[i] for i in ids]
    # Strip gold and all future supervision from the generation payload.
    dialogs=[dict(database_id=d['database_id'],interaction=[dict(utterance=t['utterance'],query='') for t in d['interaction']]) for d in original]
    for i,d in enumerate(dialogs):
        ts=teachers[str(i)]
        assert len(ts)==len(d['interaction'])
        assert all(t['db']==d['database_id'] and t['q']==d['interaction'][j]['utterance'] and t['tid']==j for j,t in enumerate(ts))
    path=HERE/f'dialogs_{ds}.jsonl';done={}
    if path.exists():
        for line in path.read_text().splitlines():
            a=json.loads(line);assert len(a['turns'])==len(dialogs[int(a['did'])]['interaction']);done[a['did']]=a
    client=LLMClient(cfg.model,cfg.base_url,cfg.api_key,retries=1,backoff=0,think=True)
    client._client=client._client.with_options(max_retries=0,timeout=300)
    prompter=make_prompter(cfg)
    lock=threading.Lock();start=time.monotonic();count=Counter()
    for d in done.values():count.update(d['request_counts'])
    status=dict(state='generating',dataset=ds,total_dialogues=len(dialogs),total_chain_turns=3*len(feedback),complete_dialogues=len(done),new_chain_turns=0)
    def save():
        status.update(elapsed_seconds=round(time.monotonic()-start,1),completed_chain_turns=3*sum(len(d['turns']) for d in done.values()),**dict(count));tmp=HERE/f'status_{ds}.tmp';tmp.write_text(json.dumps(status,indent=2));tmp.replace(HERE/f'status_{ds}.json')
    with lock:save()
    def one(i,d):
        from mtsql.planning import transition as tr
        tr._TLS.exclude_db=d['database_id'];tr._TLS.partition=None;tr._TLS.excl=None
        local=PairedClient(client);states={'own':DialogueState(dialog_id=str(i),db_id=d['database_id'])}
        for a,key in [('pool_raw','raw'),('pool_norm','normalized')]:
            st=FeedbackState(dialog_id=str(i),db_id=d['database_id']);st.teacher=[t[key] for t in teachers[str(i)]];states[a]=st
        output=[]
        for j,_ in enumerate(d['interaction']):
            arms={}
            for a,st in states.items():
                local.last=[];trace=_run_turn(cfg,local,prompter,st,i,d,j)
                trace.pop('gold',None);trace['committed_sql']=st.commits[-1].pred_sql;trace['history_carried']=st.commits[-1].carried_text;trace['requests']=copy.deepcopy(local.last)
                arms[a]=trace
                with lock:count['new_chain_turns']+=1;save()
            output.append(dict(tid=j,arms=arms))
        result=dict(did=str(i),db=d['database_id'],turns=output,request_counts=dict(local.stats))
        with lock:
            with path.open('a') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
            done[str(i)]=result;status['complete_dialogues']=len(done);count.update(local.stats);save()
        return i
    failures=[]
    with ThreadPoolExecutor(max_workers=cfg.n_workers) as pool:
        fs={pool.submit(one,i,d):i for i,d in enumerate(dialogs) if str(i) not in done}
        for f in as_completed(fs):
            try:print('COMPLETE_DIALOGUE',ds,f.result(),flush=True)
            except Exception as exc:failures.append(dict(did=fs[f],error=repr(exc)));print('FAILED_DIALOGUE',ds,fs[f],repr(exc),flush=True)
    status.update(state='complete' if not failures and len(done)==len(dialogs) else 'failed',failures=failures)
    with lock:save()
    if status['state']!='complete':raise RuntimeError('Incomplete generation; no full scoring')

if __name__=='__main__':main()
