from pathlib import Path
import re
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/"e522_peer_conditions"))
from native_roles522 import run, panel, base, obs


def targeted(prev,q):
    if base.RESET.search(q) or not q:
        return {}
    choices=[]
    for j,src in enumerate(prev):
        for f in src["facts"]:
            if f in src["borrowed"]:continue
            kind=f["kind"]
            # Broaden entity/condition access even when the receiver extracted
            # nothing. Keep aggregate/order inheritance behind explicit cues.
            rank=obs.relevance(f,q)
            if kind=="spoken_filter":
                rank=max(rank,2 if obs.CARRY.search(q) or base.mentioned(q,f["value"]) else 0)
            if kind in ("field","entity_keys") and not rank:
                tokens=[s.lower() for s in re.findall(r"[a-zA-Z]+",f["column"]) if len(s)>2 and s.lower() not in ("key","the")]
                if any(base.mentioned(q,s) for s in tokens):rank=2
            if kind in ("aggregate","group_key","rank_key") and not (obs.AGG.search(q) or obs.RANK.search(q)):continue
            if not rank:continue
            for k,dst in enumerate(prev):
                if j==k or f in dst["facts"]:continue
                choices.append((-rank,kind!="spoken_filter",bool(dst["facts"]),(k-j)%3,base.key(f),k,j,f))
    if not choices:return {}
    *_,k,j,f=min(choices,key=lambda x:x[:-1])
    return {k:(j,f)}


if __name__=="__main__":
    use_p6="p6" in sys.argv[2:]
    output=H/"p6" if use_p6 else H
    output.mkdir(exist_ok=True)
    run(sys.argv[1], slots=(0,5 if use_p6 else 4,6),roles=("Bind the relevant tables, fields and values.","Identify the requested operation and output unit." if use_p6 else "Check the entity scope and output unit.","Resolve the current referent."),
        routing={"strict":base.route,"targeted":targeted},output=output)
