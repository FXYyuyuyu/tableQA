import sys,json,re
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent
ds=sys.argv[1]
sys.path.insert(0,str(H.parent/"e448_cluster_scores"))
from suite_labels import score_job,trial

def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=1,ensure_ascii=False))

def summarize(rows):
    c=Counter();dialogues=defaultdict(list);cases=[];audit=[]
    groups=defaultdict(Counter)
    for r in rows:
        g,follow=r['correct'],bool(r["tid"])
        passed=[e for e in r["edits"] if e["ts"]]
        def witness(e,wrong=False,direct=False,incremental=False):
            return any(v["gold_confirms"] and (not wrong or not v["prev_ok"]) and (not direct or v["direct"]) and (not incremental or v["incremental"]) for v in e["evidence"])
        roles=any(witness(e,True) and e["role_confirmed"] for e in passed) and not g
        strict=any(witness(e,True,True) and e["role_confirmed"] for e in passed) and not g
        anyfix=bool(passed) and not g
        # Deterministic stress test (selection side only). No gold, no correctness labels.
        eligible={e["sql"]:e for e in r["edits"] if e["evidence"] and e["alternate"]}
        chosen=next(iter(eligible.values())) if len(eligible)==1 else None
        chosen_ok=chosen["ts"] if chosen else g
        for name,member in (("all",True),("follow",follow),("gate_first",follow and r["first"] and r["gate"]),
                            ("outside_known_design",not r["excluded_design"]),("first_follow",r["first"] and follow)):
            if not member:continue
            m=groups[name]
            for k,v in dict(rows=1,wrong=not g,correct=g,fix_by_drop=anyfix,parsed=r["parsed"],mixed_or_pure_witness=r["mixed_witness"],
                            role_correct_donor_any=not g and any(witness(e) and e["role_confirmed"] for e in passed),
                            wrong_donor=roles,wrong_donor_direct=strict,wrong_donor_new=not g and any(witness(e,True,incremental=True) and e["role_confirmed"] for e in passed),probe_triggers=chosen is not None,
                            probe_win=chosen_ok and not g,probe_loss=g and not chosen_ok,
                            exposed_correct= g and any(e["evidence"] for e in r["edits"]),
                            exposed_wrong=not g and any(e["evidence"] for e in r["edits"])).items():m[k]+=int(v)
        if roles or (not g and r["first"] and r["gate"]) or chosen:
            audit.append(dict(did=r["did"],tid=r["tid"],db=r["db"],first=r["first"],gate=r["gate"],correct=g,
                              q=r["q"],sql=r["sql"],gold=r["gold"],fix=anyfix,wrong_source=roles,probe=chosen and chosen["sql"]))
        dialogues[r["did"]].append((g,roles,anyfix,chosen_ok))
    for did,items in dialogues.items():
        baseline=all(g for g,*_ in items)
        c["dialogues"]+=1;c["failed"]+=not baseline
        c["all_errors_role_fixable"]+=not baseline and all(g or role for g,role,_,_ in items)
        c["all_errors_deletion_fixable"]+=not baseline and all(g or drop for g,_,drop,_ in items)
        c["probe_im_win"]+=not baseline and all(alt for *_,alt in items)
        c["probe_im_loss"]+=baseline and not all(alt for *_,alt in items)
        if not baseline and all(g or role for g,role,_,_ in items):cases.append(did)
    return dict(groups=groups,dialogues=c,whole_dialogue_ids=cases),audit

def main():
    tables={a:read(H/f"candidates_{ds}_{a}.json") for a in ("P167","P157")}
    path=H/f"ts_cache_{ds}.json"
    cache=dict(read(path)) if path.exists() else {}
    def key(job):return json.dumps(job,ensure_ascii=False)
    def mk(r,s):return ("train",ds,r["db"],s,r["gold"])
    prior=read(H.parent/"e523_compact_roster"/f"rows_full_{ds}.json")
    for r in prior:
        for a in ("P157","P167","P732"):
            info=r["arms"][a]
            for s,v in [(info["chosen"],info["label"]["ts"]),*zip(info["slots"],info["ok"])]:
                if s:cache[key(mk(r,s))]=bool(v)
    jobs={mk(r,e["sql"]) for rows in tables.values() for r in rows for e in r["edits"]}
    for job in jobs:assert len(trial.fixtures(job[2]))==40
    print(ds,len(jobs),"jobs",flush=True)
    with ProcessPoolExecutor(5) as pool:
        for j,v in pool.map(score_job,sorted(j for j in jobs if key(j) not in cache),chunksize=2):
            cache[key(j)]=bool(v["ts"])
    write(path,list(cache.items()))
    from audit import parts
    for roster,rows in tables.items():
        for r in rows:
            gp=parts(ds,r["db"],r["gold"])
            for e in r["edits"]:
                e["ts"]=cache[key(mk(r,e["sql"]))]
                confirmed={term for role,term in e["roles"] if gp and (role,term) in gp[2]}
                e["role_confirmed"]=confirmed=={term for _,term in e["roles"]}

        s,a=summarize(rows)
        write(H/f"results_{ds}_{roster}.json",s);write(H/f"cases_{ds}_{roster}.json",a)
        print(roster,s,flush=True)
if __name__=="__main__":main()
