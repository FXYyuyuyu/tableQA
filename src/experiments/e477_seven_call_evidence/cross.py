"""Regenerate full suffixes after the first applicable component or crowding intervention."""
import argparse
import json
import pickle
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from e477_common import DATASETS, EXPS, HERE, ROOT, panel, read, write
from e477_components import plan

CLI_ARGS=sys.argv[1:]
sys.path.insert(0,str(EXPS/'e476_evolutionary_chains'))
import generate as base
from policy import note

G=base.G

class Repair:
    def __init__(self):
        self.known=pickle.loads((EXPS/'e472_private_repaired_history'/'repair_inputs.pkl').read_bytes())
        self.lock=threading.Lock()
        self.worker=subprocess.Popen([sys.executable,str(EXPS/'e472_private_repaired_history'/'repair_process.py')],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)

    def apply(self,ds,db,sql):
        with self.lock:
            key=ds,db,sql
            if key not in self.known:
                self.worker.stdin.write(json.dumps([sql,db])+'\n')
                self.worker.stdin.flush()
                self.known[key]=json.loads(self.worker.stdout.readline())
            return self.known[key]

    def close(self):
        self.worker.stdin.close()
        assert self.worker.wait()==0


def run(ds,v2=False):
    from openai import OpenAI
    from mtsql.state.dialogue import TurnCommit
    source=base.archive(ds)
    if v2:
        from components_v2 import plan_v2
        route=plan_v2
        prereg=read(HERE/f'v2_routes_{ds}.json')
        panel_ids=set()
    else:
        route=plan
        prereg=read(HERE/f'train_routes_{ds}.json')
        panel_ids=set(panel(ds))
    output=HERE/('cross_v2_dialogs' if v2 else 'cross_dialogs')
    exposed={key.split(':')[0] for key,ops in prereg.items() if any(x['op']=='component' for x in ops.values())}
    selected={d['did']:d for d in source if d['did'] in panel_ids|exposed}
    output.mkdir(exist_ok=True)
    base.HERE=HERE
    # Reuse the strict-budget, same-endpoint request implementation and separate its cache.
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    if v2:
        tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
        cfgs=[G.RunConfig.from_yaml(str(ROOT/f'src/runs/{r}/config.yaml')) for r in base.gen.RUNS[ds]]
        raw=G.load_dialogues(ds,'train')
        ids=read(ROOT/cfgs[0].dialog_ids)
        dialogs={int(i):dict(database_id=raw[ids[int(i)]]['database_id'],
                             interaction=[dict(utterance=t['utterance'],query='')
                                          for t in raw[ids[int(i)]]['interaction']])
                 for i in selected}
        prompts={}
    else:
        tok,cfgs,prompts,dialogs=base.gen.setup(ds)
    prompt_lock=threading.Lock()
    drops={c.demo_drop for c in cfgs}
    assert len(drops)==1
    drop=drops.pop()
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
            for p in (8017,8018)]
    fixer=Repair()

    def job(item):
        did,d=item
        db=d['db']
        dest=output/f'{ds}-{did}.json'
        if dest.exists():
            return
        orig=[t['arms']['independent']['chains'] for t in d['turns']]
        shared=[[TurnCommit(t['turn_id'],t['question'],t['pred_sql'],t['response'],t['sql_state'])
                 for t in turn] for turn in orig]
        modes=('native','component','a') if did in panel_ids else ('native','component')
        first={}
        for tid in range(1,len(shared)):
            for k,a in prereg.get(f'{did}:{tid}',{}).items():
                if a['op']=='component' or did in panel_ids:
                    first.setdefault(int(k),tid)
        histories={a:[[] for _ in range(7)] for a in modes}
        out=[]
        for tid,old in enumerate(shared):
            rows={}
            for mode,hs in histories.items():
                repaired=[fixer.apply(ds,db,h[-1].pred_sql) for h in hs] if tid and mode!='native' else []
                actions=route(ds,db,repaired) if repaired else {}
                log=Counter()
                requests=[]
                for k,cfg in enumerate(cfgs):
                    action=actions.get(k)
                    if action and mode=='component' and action['op']!='component':
                        action=None
                    if action:
                        log[action['op']]+=1
                    affected=(k in first and tid>=first[k]) or hs[k]!=[t[k] for t in shared[:tid]] or action
                    if not affected:
                        commit=old[k]
                        req=None
                    else:
                        anchor=action.get('sql') if action else None
                        state=G.DialogueState(dialog_id=did,db_id=db,
                                             commits=base.view(hs[k],'x' if anchor else None,anchor))
                        hint=note('m3',k,action,repaired,[]) if action and action['op']=='m3' else ''
                        client=base.SingleCall(models[(int(did)+k)%2],tok,cfg,hint,ds)
                        G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
                        G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
                        G.TR._TLS.excl=None
                        if v2:
                            with prompt_lock:
                                if k not in prompts:
                                    prompts[k]=G.make_prompter(cfg)
                        G._run_turn(cfg,client,prompts[k],state,int(did),dialogs[int(did)],tid)
                        assert client.key
                        req=client.key
                        commit=state.commits[-1]
                    hs[k].append(commit)
                    requests.append(req)
                rows[mode]=dict(sqls=[h[-1].pred_sql for h in hs],keys=requests,ops=log,override=None)
            out.append(dict(arms=rows))
        write(dest,dict(did=did,db=db,turns=out))
        print('DONE',ds,did,flush=True)

    try:
        with ThreadPoolExecutor(14) as pool:
            list(pool.map(job,selected.items()))
    finally:
        fixer.close()
        for model in models:
            model.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DATASETS)
    p.add_argument('--v2',action='store_true')
    args=p.parse_args(CLI_ARGS)
    run(args.dataset,args.v2)
