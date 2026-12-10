"""Causal suffix contrasts for protected-niche reset and two orthogonal mutations."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256

from common482 import DATASETS, HERE, chains, read, snapshots, sqls, write
from empty482 import G, commit, configure, native, setup_slots
from waves import packet
from mtsql.gen.paradigms import _shuffle_schema
from mtsql.schema.mschema import build_mschema

ARMS=('control','reset','mutation')


class MutationCall(native.SingleCall):
    def __init__(self, model,tok,cfg,ds,mode,seed,source=None,schema=None,preview=None):
        super().__init__(model,tok,cfg,'',ds)
        self.mode,self.seed=mode,seed
        self.source,self.schema,self.preview=source,schema,preview

    def chat(self,messages,max_tokens=4000,**kwargs):
        assert self.key is None
        kwargs.setdefault('think',self.cfg.think)
        temperature=0.0
        top_p=1.0
        if self.mode=='schema':
            # Use the original slot instruction/demonstrations, changing only the
            # target database schema view and the immediately preceding SQL view.
            assert self.source and self.schema
            found=any(self.source in m['content'] for m in messages)
            if not found:
                raise ValueError('Target schema did not match the original prompt')
            messages=[dict(m,content=m['content'].replace(self.source,self.schema)) for m in messages]
            hint=('The preceding question had these observed source-database output columns and '
                  'example rows. The preview is partial. Use the current user wording to resolve '
                  'the referent and the requested output, keeping your normal response format.\n'+self.preview)
        else:
            temperature,top_p=0.6,0.95
            hint=('Use a self-contained query plan. Prefer a CTE or a nested subquery to express a '
                  'grouping, intermediate entity set, or dependency when useful; avoid redundant '
                  'nesting. Keep your normal response format and answer the user request directly.')
        messages=[*messages[:-1],dict(messages[-1],content=messages[-1]['content']+'\n\n'+hint)]
        length=len(self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                               enable_thinking=kwargs['think']))
        budget=min(max_tokens,16384-length-128)
        assert budget>0
        decoding=dict(temperature=temperature,top_p=top_p,seed=self.seed)
        self.key=G.request_key(messages,budget,dict(kwargs,endpoint=str(self.model.base_url),**decoding))
        path=HERE/'requests'/self.ds/(self.key+'.json')
        with native.LOCKS[int(self.key[:6],16)%len(native.LOCKS)]:
            if not path.exists():
                result=self.model.chat.completions.create(model='Qwen3-8B',messages=messages,
                    max_tokens=budget,**decoding,
                    extra_body={'chat_template_kwargs':{'enable_thinking':kwargs['think']}})
                assert result.model=='Qwen3-8B'
                choice=result.choices[0]
                native.dump(path,dict(text=choice.message.content or ' ',usage=result.usage.model_dump(),
                                      finish=choice.finish_reason,variant=self.mode))
            return read(path)['text']


def evidence(ds,db,sql):
    r=packet(ds,db,sql)
    return json.dumps({k:r[k] for k in ('columns','sample','rows') if k in r},ensure_ascii=False)


def schema_view(ds,db,show):
    brief=_shuffle_schema(build_mschema(ds,db),db,'mschema')
    return brief+'\nPrevious output columns and preview: '+show


def call(ds,did,db,tid,k,dialog,history,view,cfg,prompter,tok,models,mode=None,preview=None):
    model=models[(int(did)+k)%2]
    state=G.DialogueState(dialog_id=did,db_id=db,commits=list(view))
    if mode:
        seed=int.from_bytes(sha256(f'e482/{ds}/{did}/{tid}/{k}'.encode()).digest()[:4],'big')%(2**31)
        source=prompter._pm.get_db_prompt(prompter._args,db) if mode=='schema' else None
        schema=schema_view(ds,db,preview) if mode=='schema' else None
        client=MutationCall(model,tok,cfg,ds,mode,seed,source,schema,preview)
    else:
        client=native.SingleCall(model,tok,cfg,'',ds)
    configure(cfg,db)
    G._run_turn(cfg,client,prompter,state,int(did),dialog,tid)
    assert client.key and len(state.commits)==tid+1
    new=state.commits[-1]
    return history+[new],client.key


def generate(ds,workers,did_filter):
    from openai import OpenAI
    plan={r['did']:r for r in read(HERE/f'niche_plan_{ds}.json')['dialogues']
          if any(x['route'] for x in r['exposures']) and (not did_filter or r['did'] in did_filter)}
    (HERE/'niche_dialogs').mkdir(exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    native.HERE=HERE
    affected={k for r in plan.values() for x in r['exposures'] if x['route']
              for key in ('reset','mutation') for k in x['route'][key]}
    if not affected:
        return
    tok,cfgs,prompts=setup_slots(ds,affected)
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
            for p in (8017,8018)]

    def work(d):
        did,db=d['did'],d['db']
        out=HERE/'niche_dialogs'/f'{ds}-{did}.json'
        if out.exists():
            return
        raw=[chains(t) for t in d['turns']]
        original=[[commit(t[k]) for k in range(7)] for t in raw]
        boundaries={x['tid']:x['route'] for x in plan[did]['exposures'] if x['route']}
        begin=min(boundaries)
        histories={a:[[original[j][k] for j in range(begin)] for k in range(7)] for a in ARMS}
        dialogue=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in raw])
        outputs=[]
        changed=set()
        for tid in range(begin,len(raw)):
            route=boundaries.get(tid)
            if route:
                changed.update(route['reset'])
                changed.update(route['mutation'])
            arms={}
            for name in ARMS:
                query,requests=sqls(raw[tid]),{}
                for k in range(7):
                    history=histories[name][k]
                    if k not in changed:
                        history.append(original[tid][k])
                        continue
                    if route and name!='control' and k in route['reset']:
                        history=native.view(history,'x',route['donor'])
                    view=history
                    mode,preview=None,None
                    if route and name=='mutation' and k in route['mutation']:
                        if k==route['mutation'][0]:
                            mode='schema'
                            preview=evidence(ds,db,route['donor'])
                            view=history[:-1]+[replace(history[-1],pred_sql='',carried_text=preview,sql_state={})]
                        else:
                            mode='sample'
                    new,key=call(ds,did,db,tid,k,dialogue,history,view,cfgs[k],prompts[k],tok,models,mode,preview)
                    histories[name][k]=new
                    query[k]=new[-1].pred_sql
                    requests[k]=key
                arms[name]=dict(sqls=query,requests=requests)
            outputs.append(dict(tid=tid,route=route,arms=arms))
        write(out,dict(did=did,db=db,turns=outputs))
        print(ds,did,'complete',flush=True)

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work,(d for d in snapshots(ds) if d['did'] in plan)))
    finally:
        for model in models:
            model.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DATASETS)
    p.add_argument('--workers',type=int,default=14)
    p.add_argument('--did',action='append')
    args=p.parse_args()
    generate(args.ds,args.workers,args.did)
