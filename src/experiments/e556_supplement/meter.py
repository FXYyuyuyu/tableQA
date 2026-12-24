from devrows import *
import sys,os,statistics
os.environ['RAYON_NUM_THREADS']='3'
sys.path.insert(0,str(E/'e396_dev_history'))
from generate import gen,make_prompters
from mtsql.state.dialogue import TurnCommit
G=gen.G
tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
class Done(BaseException):pass
class Capture:
    def chat(self,messages,**kwargs):
        self.prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=kwargs.get('think',True))
        raise Done()
def run(ds):
    runs=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]['runs'][7:13]
    dirs=[root/'src/runs'/r['run'] for r in runs]
    cfgs=[G.RunConfig.from_yaml(str(p/'config.yaml')) for p in dirs]
    prompts=make_prompters(cfgs)
    G.TR._DROP=set()
    diags=G.load_dialogues(ds,'dev')
    rows=[]
    def one(k,p):
        cfg=cfgs[k]
        assert cfg.think and cfg.history_mode=='response' and not cfg.demo_drop
        a={(str(t['dialog_id']),t['turn_id']):t for t in map(json.loads,(p/'traces.jsonl').open())}
        buf=[];resp=[];rr=[]
        for i,d in enumerate(diags):
            db=d['database_id'];state=G.DialogueState(dialog_id=str(i),db_id=db)
            G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
            G.TR._TLS.partition=None;G.TR._TLS.excl=None
            for j,t in enumerate(d['interaction']):
                tr=a[str(i),j];assert tr['question']==t['utterance']
                c=Capture()
                try:G._run_turn(cfg,c,prompts[k],state,i,d,j)
                except Done:pass
                buf.append(c.prompt);resp.append(tr['response'] or '')
                rr.append(dict(ds=ds,slot=k,did=i,tid=j,lat=tr['latency_s']))
                state.commits.append(TurnCommit(j,tr['question'],tr['pred_sql'],tr['response'],tr['sql_state']))
        for key,strings in [('prompt',buf),('output',resp)]:
            for j in range(0,len(strings),64):
                for r,enc in zip(rr[j:j+64],tok(strings[j:j+64],add_special_tokens=False)['input_ids']):r[key]=len(enc)

        print(ds,k,len(rr),sum(t['prompt'] for t in rr),sum(t['output'] for t in rr))
        save('sc_'+ds+'_'+str(k),rr)
    jobs=[]
    for k,p in enumerate(dirs):
        if (H/f'sc_{ds}_{k}.csv').exists():continue
        pid=os.fork()
        if not pid:
            one(k,p)
            os._exit(0)
        jobs.append(pid)
    assert sum(os.waitpid(pid,0)[1] for pid in jobs)==0
    for k in range(6):rows.extend(csv.DictReader((H/f'sc_{ds}_{k}.csv').open()))
    save('sc_'+ds,rows)
for ds in ['sparc','cosql']:run(ds)
