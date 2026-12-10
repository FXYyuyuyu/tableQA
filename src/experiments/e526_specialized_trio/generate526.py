"""Generate three full native trajectories for each matched experimental arm."""
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from policy526 import HERE, SLOTS, ARMS, evidence, fingerprint, hint, observations, request_text

EXPS = HERE.parent
sys.path.insert(0, str(EXPS / "e482_niche_mutation"))
from empty482 import G, configure, native, setup_slots

COUNTS = {"sparc": (420,1233), "cosql": (600,2058)}


def dialogs(ds):
    path = EXPS / "e383_baseline_interface" / f"pool_{ds}_scoped_values.json"
    data = collections.defaultdict(list)
    with path.open() as source:
        for r in json.load(source):
            assert r["tid"] == len(data[r["did"]])
            data[r["did"]].append({k:r[k] for k in ("db","q","tid")})
    assert (len(data), sum(map(len,data.values()))) == COUNTS[ds]
    return data


def run(ds, workers):
    data = dialogs(ds)
    folder = HERE / "rollouts" / ds
    folder.mkdir(parents=True, exist_ok=True)
    native.HERE = HERE
    (HERE / "requests" / ds).mkdir(parents=True, exist_ok=True)
    tok, configs, prompts = setup_slots(ds,SLOTS)
    models = [OpenAI(base_url=f"http://127.0.0.1:{p}/v1",api_key="EMPTY",timeout=600,max_retries=1)
              for p in (8017,8018)]

    def work(did, rows):
        target = folder / f"{did}.json"
        if target.exists():
            saved = json.loads(target.read_text())
            assert len(saved)==len(rows) and all(set(r)==set(ARMS) for r in saved)
            return
        db = rows[0]["db"]
        conv = dict(database_id=db,interaction=[dict(utterance=r["q"],query="") for r in rows])
        states = {a:[G.DialogueState(dialog_id=did,db_id=db) for _ in SLOTS] for a in ARMS}
        rollout = []
        for tid,row in enumerate(rows):
            request = request_text(row["q"])
            step = {}
            for a in ARMS:
                prev = rollout[-1][a] if tid else []
                personal, edges = evidence(prev,request,a=="peer",f"{ds}/{did}/{tid}") if tid and a!="roles" else ([[] for _ in SLOTS],{})
                generated=[]
                for k,slot in enumerate(SLOTS):
                    cfg=configs[slot]
                    source, fact = edges.get(k,(None,None))
                    sent = [fact] if fact is not None else []
                    state=states[a][k]
                    prompt_hint=hint(k,a,tid,request,personal[k],sent)
                    llm=native.SingleCall(models[(int(did)+k)%2],tok,cfg,prompt_hint,ds)
                    configure(cfg,db)
                    trace=G._run_turn(cfg,llm,prompts[slot],state,int(did),conv,tid)
                    assert llm.key and len(state.commits)==tid+1
                    sql=trace["pred_sql"] or ""
                    facts=observations.facts(ds,db,sql,row["q"]) if sql else []
                    tainted=set(prev[k]["nonlocal_origins"]) if prev else set()
                    tainted.update(map(fingerprint,sent))
                    generated.append(dict(slot=slot+1,request=llm.key,sql=sql,facts=facts,own=personal[k],
                                          source=SLOTS[source]+1 if source is not None else None,borrowed=sent,
                                          nonlocal_origins=sorted(tainted)))
                step[a]=generated
            if tid==0:
                assert len({tuple(v["request"] for v in step[a]) for a in ARMS})==1
            rollout.append(step)
        tmp=target.with_suffix(".tmp")
        tmp.write_text(json.dumps(rollout,ensure_ascii=False))
        tmp.replace(target)

    failures={}
    try:
        with ThreadPoolExecutor(workers) as pool:
            tasks={pool.submit(work,did,rows):did for did,rows in data.items()}
            for n,f in enumerate(as_completed(tasks),1):
                did=tasks[f]
                try:
                    f.result()
                except Exception as err:
                    failures[did]=repr(err)
                print("dialogue",ds,did,"done",n,"/",len(data),failures.get(did,"ok"),flush=True)
    finally:
        for m in models:m.close()
    if failures:
        (HERE/f"failed_{ds}.json").write_text(json.dumps(failures,indent=2))
        raise RuntimeError(f"{ds}: {len(failures)} incomplete dialogues")


if __name__=="__main__":
    run(sys.argv[1],int(os.environ.get("WORKERS","20")))
