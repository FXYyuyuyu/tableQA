"""Roll one fixed native recipient from the first observable six-chain disagreement."""
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(EXPS / "e482_niche_mutation"))
from empty482 import G, commit, configure, native, setup_slots
from common482 import chains, execute, groups, read, snapshots, sqls, write
from terminal479 import summary
from waves import packet

RECEIVER = 6
CORE = tuple(range(RECEIVER))
ARMS = ("control", "pulse", "shared")
REFERENCE = re.compile(r"\b(?:these|those|them|their|its|same|among|of the above)\b", re.I)
RESET = re.compile(r"\b(?:instead|without|except|regardless|ignore|other than)\b", re.I)


def dialogues(ds, split):
    if split == "train":
        return list(snapshots(ds))
    folder = EXPS / "e396_dev_history" / ds
    return [read(p) for p in sorted(folder.glob("*.json"), key=lambda p:int(p.stem))]


def routes(ds, dialog, core=CORE):
    result = []
    db = dialog["db"]
    for turn in dialog["turns"]:
        pool = sqls(chains(turn))
        ranked = groups(ds, db, pool, core)[:2] if turn["tid"] else []
        usable = (len(ranked) == 2 and len(ranked[1]) >= 2
                  and len(ranked[0])-len(ranked[1]) <= 1
                  and all(execute(ds, db, pool[g[0]])[0] == "ok" for g in ranked))
        result.append([pool[g[0]] for g in ranked] if usable else None)
    return result


def atoms(ds, db, sql, words):
    return {
        (v["column"].lower(), v["comparison"], v["literal"])
        for v in summary(ds, db, sql).get("comparisons", [])
        if v["literal"] and re.search(r"(?<!\w)" + re.escape(v["literal"]) + r"(?!\w)", words, re.I)
    }


def message(ds, did, db, tid, options, prior, words, question):
    payload = {}
    if options:
        order = hashlib.sha256(f"520/{ds}/{did}/{tid}".encode()).digest()[0] % 2
        a,b = options[::(1 if not order else -1)]
        cards = []
        for s in (a,b):
            result = packet(ds, db, s)
            conditions = summary(ds, db, s)
            cards.append(dict(observed={k:result[k] for k in ("rows","columns","sample") if k in result},
                              conditions=conditions, spoken_conditions=sorted(atoms(ds,db,s,words))))
        payload["competing_interpretations"] = cards
    if prior and REFERENCE.search(question) and not RESET.search(question):
        payload["previously_accepted_spoken_conditions"] = sorted(prior)
    if not payload:
        return ""
    return (
        "Use the following observations only to check the exact dialogue wording. "
        "Both current interpretations may be wrong. Keep a prior restriction only when "
        "the user still refers to the restricted set. Distinguish returned attributes "
        "from columns used for filtering or ranking. Keep your original response format.\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def setup(ds, split):
    tok, cfgs, prompts = setup_slots(ds, (RECEIVER,))
    if split == "dev":
        audit = read(EXPS / "e394_budget_audit/audit_report.json")
        source = audit["datasets"][ds]["runs"][RECEIVER]["run"]
        cfg = G.RunConfig.from_yaml(str(ROOT / "src/runs" / source / "config.yaml"))
        G.TR._DROP = set(read(ROOT/cfg.demo_drop)) if cfg.demo_drop else set()
        cfgs[RECEIVER] = cfg
        prompts[RECEIVER] = G.make_prompter(cfg)
    return tok, cfgs[RECEIVER], prompts[RECEIVER]


def generate(ds, split, *, data=None, core=CORE, arms=ARMS, output=HERE, request_root=None):
    if data is None:
        data = dialogues(ds,split)
    expected = {("sparc","train"):420,("cosql","train"):600,("sparc","dev"):422,("cosql","dev"):293}
    assert len(data) == expected[ds,split]
    active = []
    for d in data:
        plan = routes(ds,d,core)
        first = next((i for i, r in enumerate(plan) if r), None)
        if first is not None:
            active.append((d, plan, first))
    folder = output / split / ds
    folder.mkdir(parents=True, exist_ok=True)
    target = output / f"plan_{split}_{ds}.json"
    index = {d["did"]: dict(db=d["db"], first=first, turns=len(plan), gates=[i for i,r in enumerate(plan) if r])
             for d,plan,first in active}
    if target.exists():
        assert read(target) == index
    else:
        write(target,index)
    print(ds,split,"eligible",len(active),"with later turns",sum(first+1<len(plan) for d,plan,first in active),flush=True)
    native.HERE = request_root or output / split
    (native.HERE / "requests" / ds).mkdir(parents=True,exist_ok=True)
    tok,cfg,prompt = setup(ds,split)
    models = [OpenAI(base_url=f"http://127.0.0.1:{p}/v1",api_key="EMPTY",max_retries=1,timeout=500)
              for p in (8017,8018)]

    def work(task):
        d, plan, first = task
        did,db = d["did"],d["db"]
        dst=folder / f"{did}.json"
        if dst.exists():
            assert len(read(dst)["turns"]) == len(plan)-first
            return
        traces=[chains(t) for t in d["turns"]]
        assert all(len(t)==7 for t in traces)
        questions=[t[0]["question"] for t in traces]
        conversation=dict(database_id=db,interaction=[dict(utterance=q,query="") for q in questions])
        prefix=[commit(turn[RECEIVER]) for turn in traces[:first]]
        states={a:G.DialogueState(dialog_id=did,db_id=db,commits=list(prefix)) for a in arms}
        turns=[]
        accepted=set()
        model=models[(int(did)+RECEIVER)%2]
        for tid in range(first,len(traces)):
            pool=sqls(traces[tid])
            words=" ".join(questions[:tid+1])
            description=dict(tid=tid, arms={})
            for a in arms:
                state=states[a]
                prior=accepted if a=="shared" else set()
                options=plan[tid] if a=="shared" or (a=="pulse" and tid==first) else None
                hint=message(ds,did,db,tid,options,prior,words,questions[tid])
                client=native.SingleCall(model,tok,cfg,hint,ds)
                configure(cfg,db)
                trace=G._run_turn(cfg,client,prompt,state,int(did),conversation,tid)
                assert len(state.commits)==tid+1 and client.key
                new_sql=trace["pred_sql"]
                if a=="shared":
                    actual=atoms(ds,db,new_sql,words)
                    earlier=atoms(ds,db,state.commits[-2].pred_sql," ".join(questions[:tid]))
                    if options and execute(ds,db,new_sql)[0]=="ok":
                        proposed=set.union(set(),*(atoms(ds,db,s,words) for s in options))
                        accepted=(prior|((actual & proposed)-earlier)) & actual
                    else:
                        accepted=prior & actual
                description["arms"][a]=dict(sqls=pool[:RECEIVER]+[new_sql],request=client.key,
                                            has_message=bool(hint),accepted=sorted(accepted) if a=="shared" else [])
            if tid==first and "shared" in arms:
                assert description["arms"]["pulse"]["request"] == description["arms"]["shared"]["request"]
            turns.append(description)
        write(dst,dict(did=did,db=db,first=first,turns=turns))
        print("SAVED",ds,split,did,flush=True)

    try:
        with ThreadPoolExecutor(int(os.environ.get("WORKERS","16"))) as pool:
            list(pool.map(work,active))
    finally:
        for model in models:
            model.close()


if __name__=="__main__":
    generate(*sys.argv[1:])
