from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,os,re,sys,threading
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path[:0]=[str(EXPS/'e438_rowset_generation'),str(EXPS/'e392_history_factorial')]
import generate as gen
from smoke import G
from compiler import compile_answer
import stream_transport
stream_transport.H=HERE
TRIGGER=re.compile(r'\b(those|these|among|at least|more than|fewer than|each|per|both|who have not|who do not)\b',re.I)
PLAN='While planning, decide what a qualifying row represents and whether the outer population consists of the original entities, all entities with a previously displayed value, or one row per group. If group membership or an aggregate threshold is needed, identify the intermediate key or measure and how the outer query consumes it. Keep simple queries direct. '
PAIR='If a separate relation is needed, emit two additional single-line fields before the SQL line: INNER: SELECT ... (give each output a column name), and OUTER: SELECT ... (read __scope exactly once as the intermediate relation). Otherwise omit both. Always emit the usual complete SQL as fallback. '
LOCKS=[threading.Lock() for _ in range(97)]
class NativeClient:
    def __init__(self,tok,port,path):
        self.tokenizer=tok;self.path=path;self.stream=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{port}/v1','EMPTY',retries=1,backoff=0,think=True)
        self.stream._client=self.stream._client.with_options(max_retries=0,timeout=300)
    def chat(self,messages,max_tokens,think=False):
        assert think
        n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=True))
        cap=min(max_tokens,16384-n-128)
        assert cap>=512
        key=G.request_key(messages,cap,dict(think=True))
        f=HERE/'requests'/(key+'.json')
        with LOCKS[int(key[:4],16)%len(LOCKS)]:
            if not f.exists():
                s=self.stream.chat(messages,max_tokens=cap,think=True)
                fallback=('<think>' in s and '</think>' not in s) or not re.search(r'\b(SELECT|WITH)\b',s.split('</think>')[-1],re.I)
                if fallback:s=self.stream.chat(messages,max_tokens=cap,think=False)
                gen.write(f,dict(messages=messages,budget=cap,response=s,fallback=fallback))
        p=gen.read(f);assert p['messages']==messages
        ans=p['response'];self.key=key;self.reason='standard';self.compiled_sql=None
        if self.compile:
            tail=ans.split('</think>')[-1]
            sql,self.reason=compile_answer(tail,self.path)
            if sql:
                self.compiled_sql=sql
                # Strip the alternative fragments from future history; only commit the accepted operation.
                clean=re.sub(r'(?im)^\s*(?:INNER|OUTER|SQL):.*$','',tail).strip()
                return clean+'\nSQL: '+sql
        return ans

def run(ds,d,record,cfg,prompter,tok):
    dest=HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json"
    if dest.exists():return
    states={a:gen.DialogueState(d['did'],d['db']) for a in ('text','compiled','native')}
    fork={a:False for a in states}
    client=NativeClient(tok,8017+int(d['did'])%2,gen.ROOT/'data'/ds/'database'/d['db']/(d['db']+'.sqlite'))
    dialog=dict(database_id=d['db'],interaction=[dict(utterance=q,query='') for q in d['qs']])
    out=[]
    for j,q in enumerate(d['qs']):
        pred={}
        old=record['turns'][j]['arms']['independent']['chains'][1]
        assert q==old['question']
        for a,state in states.items():
            active=bool(TRIGGER.search(q))
            fork[a]=fork[a] or active
            if not fork[a]:
                state.commit(j,q,old['pred_sql'],old['response'])
                pred[a]=dict(sql=old['pred_sql'],reason='archived_prefix')
                continue
            state._fb_note=(PLAN+(PAIR if a=='compiled' else '')+'\n') if a!='native' and active else ''
            client.compile=a=='compiled' and active
            client.reason='standard';client.key=None;client.compiled_sql=None
            tr=G._run_turn(cfg,client,prompter,state,int(d['did']),dialog,j)
            assert client.key and tr['response'].strip()
            pred[a]=dict(sql=tr['pred_sql'],request=client.key,reason=client.reason,compiled_sql=client.compiled_sql,active=active)
        out.append(dict(did=d['did'],tid=j,db=d['db'],q=q,arms=pred))
    gen.write(dest,out)
def main():
    for f in ('requests','dialogs'):(HERE/f).mkdir(exist_ok=True)
    used={d['db'] for ds in gen.RUNS for d in gen.read(EXPS/'e447_relation_slot'/f'panel_mirror_{ds}.json')}
    tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in gen.RUNS:
        cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/('e318t_plan1' if ds=='sparc' else 'e326t_plan1')/'config.yaml'))
        prompter=gen.make_prompter(cfg)
        assert cfg.think and cfg.plan_single_call and cfg.history_mode=='response'
        archive={d['did']:d for d in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        panel=[];seen=set(used)
        for d in sorted(archive.values(),key=lambda x:gen.digest(['e450',ds,x['did']])):
            qs=[t['arms']['independent']['chains'][1]['question'] for t in d['turns']]
            if d['db'] not in seen and any(map(TRIGGER.search,qs)):
                panel.append(dict(db=d['db'],did=d['did'],qs=qs));seen.add(d['db'])
            if len(panel)==24:break
        gen.write(HERE/f'panel_mirror_{ds}.json',panel)
        with ThreadPoolExecutor(18) as pool:list(pool.map(lambda d:run(ds,d,archive[d['did']],cfg,prompter,tok),panel))
        print(ds,len(panel),flush=True)
if __name__=='__main__':main()
