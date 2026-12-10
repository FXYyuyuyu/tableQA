"""Replicate the e479 single-slot prompt on two fresh paired runs."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'e479_constraint_sharing'
sys.path.insert(0,str(HERE.parent/'e482_niche_mutation'))
from empty482 import G, commit, configure, native, setup_slots
from common482 import chains, read, snapshots, write
from terminal479 import RECEIVERS, hints


def run(ds,clean=False):
    from openai import OpenAI
    cases = {x['did']:x for x in read(OLD/f'six_{ds}.json')['cases']}
    if clean:
        cases = {x['did']:x for x in read(HERE/f'clean_{ds}.json')}
    routes = {x['did']:x for x in read(OLD/f'terminal_cases_{ds}.json')}
    (HERE/'events').mkdir(exist_ok=True)
    for rep in (1,2):
        (HERE/'requests'/str(rep)/ds).mkdir(parents=True,exist_ok=True)
    native.HERE = HERE
    tok,cfgs,prompts = setup_slots(ds,RECEIVERS)
    models = [OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=600,max_retries=2)
              for p in (8017,8018)]

    def work(d):
        did,db = d['did'],d['db']
        path = HERE/'events'/f'{ds}-{did}.json'
        if path.exists():
            return
        row = cases[did]
        k,tid = row['recipient'],row['tid']
        traces = [chains(t) for t in d['turns']]
        old = read(OLD/'terminal_dialogs'/f'{ds}-{did}.json')['arms']
        raw = [t['pred_sql'] for t in traces[tid]]
        choices = [raw[g[0]] for g in routes[did]['groups']]
        note = hints(ds,did,db,tid,choices,'conditions')[RECEIVERS.index(k)]
        dialog = dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in traces])
        outputs = {}
        for rep in (1,2):
            order = ('control','conditions')
            if (int(did)+rep)%2:
                order = order[::-1]
            for arm in order:
                cfg = cfgs[k]
                state = G.DialogueState(dialog_id=did,db_id=db,commits=[commit(t[k]) for t in traces[:tid]])
                client = native.SingleCall(models[(int(did)+k)%2],tok,cfg,note if arm=='conditions' else '',f'{rep}/{ds}')
                configure(cfg,db)
                G._run_turn(cfg,client,prompts[k],state,int(did),dialog,tid)
                assert client.key == old[arm]['keys'][str(k)],(ds,did,k,arm,client.key,old[arm]['keys'][str(k)])
                outputs[arm+str(rep)] = dict(sql=state.commits[-1].pred_sql,key=client.key)
        write(path,dict(did=did,db=db,tid=tid,recipient=k,outputs=outputs))
        print('done',ds,did,flush=True)

    try:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(work,(d for d in snapshots(ds) if d['did'] in cases)))
    finally:
        for m in models:
            m.close()


if __name__=='__main__':
    run(sys.argv[1],'--clean' in sys.argv)
