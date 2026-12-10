"""Use the exact existing P2/P4 templates with gated evidence and private continuation."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from e477_common import DATASETS, EXPS, HERE, ROOT, WAVE, execute, panel, ranked_groups, read, wave_gate, write
from waves import difference, packet
from reference_gate import contested_reference

CLI_ARGS=sys.argv[1:]
import generate as base

G=base.G
ARCHIVE=EXPS/'e476_evolutionary_chains'/'requests'


class NativeCall(base.SingleCall):
    def chat(self,messages,max_tokens=4000,**kwargs):
        kwargs.setdefault('think',self.cfg.think)
        if not self.hint:
            length=len(self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                     enable_thinking=kwargs['think']))
            budget=min(max_tokens,16384-length-128)
            key=G.request_key(messages,budget,dict(kwargs,endpoint=str(self.model.base_url)))
            p=ARCHIVE/self.ds/(key+'.json')
            if p.is_file():
                assert self.key is None
                self.key=key
                return read(p)['text']
        return super().chat(messages,max_tokens,**kwargs)


@lru_cache(maxsize=1)
def load_native(ds):
    wanted=set(panel(ds))
    tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    cfgs={k:G.RunConfig.from_yaml(str(ROOT/f'src/runs/{base.gen.RUNS[ds][k]}/config.yaml')) for k in WAVE}
    full=G.load_dialogues(ds,'train')
    ids=read(ROOT/cfgs[WAVE[0]].dialog_ids)
    dialogs={int(d):dict(database_id=full[ids[int(d)]]['database_id'],
                         interaction=[dict(utterance=t['utterance'],query='') for t in full[ids[int(d)]]['interaction']])
             for d in wanted}
    return tok,cfgs,{k:G.make_prompter(c) for k,c in cfgs.items()},dialogs


def run(ds,references=False,share_previous=False):
    from openai import OpenAI
    name='native_ref_history' if share_previous else 'native_ref' if references else 'native_b'
    outdir=HERE/(name+'_dialogs')
    outdir.mkdir(exist_ok=True)
    if references:
        from json import loads
        with (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as stream:
            selected=set(panel(ds))
            questions={d['did']:[t['arms']['independent']['chains'][0]['question'] for t in d['turns']]
                       for d in map(loads,stream) if d['did'] in selected}
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    base.HERE=HERE
    tok,cfgs,prompts,dialogs=load_native(ds)
    drops={c.demo_drop for c in cfgs.values()}
    assert len(drops)==1
    drop=drops.pop()
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
            for p in (8017,8018)]

    def job(item):
        did,d=item
        dest=outdir/f'{ds}-{did}.json'
        if dest.exists():return
        db=d['db']
        histories={key:[[] for _ in WAVE] for key in ('native_b','native_control')}
        rows=[]
        past_core=[]
        for tid,t in enumerate(d['turns']):
            old=t['independent']
            sqls=[c['sql'] for c in old]
            gate,groups=wave_gate(ds,db,sqls)
            previous=list(past_core)
            if tid:
                for i,k in enumerate(WAVE):
                    previous[k]=histories['native_b'][i][-1].pred_sql
            offer=gate=='weak' and tid
            if references and offer:
                offer=contested_reference(ds,db,questions[did][tid],previous)
            proposals=[packet(ds,db,sqls[g[0]],len(g)) for g in groups[:2]] if offer else []
            evidence=dict(proposals=proposals,differences=difference(proposals[0]['sql'],proposals[1]['sql'])
                          if len(proposals)==2 else {})
            if share_previous and offer:
                prior=ranked_groups(ds,db,previous,range(7))
                evidence['previous_turn_interpretations']=[
                    packet(ds,db,previous[g[0]],len(g)) for g in prior
                    if len(g)>=2 and execute(ds,db,previous[g[0]])[0]=='ok'][:2]
            past_core=sqls
            hint=('Independent first-wave predictions for the current question. Use them as fallible evidence. '
                  'Compare the relevant constraints, entities and requested output using the user text. '
                  'Follow your original response format.\n'+json.dumps(evidence,ensure_ascii=False)) if proposals else ''
            arms={}
            for arm,hist in histories.items():
                sql=list(sqls)
                keys=[]
                for i,k in enumerate(WAVE):
                    cfg=cfgs[k]
                    client=NativeCall(models[(int(did)+k)%2],tok,cfg,hint if arm=='native_b' else '',ds)
                    state=G.DialogueState(dialog_id=did,db_id=db,commits=list(hist[i]))
                    G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
                    G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
                    G.TR._TLS.excl=None
                    G._run_turn(cfg,client,prompts[k],state,int(did),dialogs[int(did)],tid)
                    c=state.commits[-1]
                    if arm=='native_control':
                        assert client.key==old[k]['request'],(ds,did,tid,k)
                        assert c.pred_sql==sql[k],(ds,did,tid,k)
                    hist[i].append(c)
                    sql[k]=c.pred_sql
                    keys.append(client.key)
                arms[arm]=dict(sqls=sql,keys=keys,override=None)
            rows.append(dict(gate=gate,offered=bool(offer),arms=arms))
        write(dest,dict(did=did,db=db,turns=rows))
        print('DONE',ds,did,flush=True)

    try:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(job,panel(ds).items()))
    finally:
        for model in models:model.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DATASETS)
    p.add_argument('--references',action='store_true')
    args=p.parse_args(CLI_ARGS)
    run(args.dataset,args.references)
    if args.references:
        run(args.dataset,True,True)
