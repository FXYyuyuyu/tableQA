"""Audit changed submissions, provenance and same-panel baselines."""
from collections import Counter,defaultdict
from native522 import H,read,write,key

def check(root,ds):
    rows=read(root/f"scored_{ds}.json")
    counts=Counter()
    turns=[]
    by=defaultdict(list)
    for r in rows:by[r['did']].append(r)
    for did,group in by.items():
        trace=read(root/ds/f"{did}.json")
        prior=False
        for i,(r,step) in enumerate(zip(group,trace)):
            own,peer=step["own"],step["peer"]
            assert r["tid"]==i
            for k,x in enumerate(peer):
                if x["borrowed"]:
                    src=x["source"];f=x["borrowed"][0]
                    assert i and k!=src and f in trace[i-1]["peer"][src]["facts"] and f not in trace[i-1]["peer"][k]["facts"]
            sent=any(x["borrowed"] for x in peer)
            if not prior and not sent:
                assert [s["request"] for s in own]==[s["request"] for s in peer]
            if i:
                prev=trace[i-1]["own"]
                features=[{key(f) for f in x["facts"]} for x in prev]
                counts["followups"]+=1
                counts["previous_sql_text_differs"]+=len(set(x["sql"] for x in prev))>1
                counts["all_own_facts_empty"]+=not any(features)
                counts["previous_facts_differ"]+=len(set.union(*features))>len(set.intersection(*features))
            a,b=r["arms"]["peer"],r["arms"]["own"]
            if a["ts"]!=b["ts"]:
                turns.append(dict(did=did,tid=i,db=r["db"],question=r["q"],message_here=sent,earlier_message=prior,
                                  gain=int(a["ts"])-int(b["ts"]),own=b["chosen"],peer=a["chosen"]))
            prior|=sent
        counts["dialogues_receiving_messages"]+=prior
    return dict(counts=counts,submission_flips=turns)

if __name__=="__main__":
    result={}
    for name,root in (("pilot",H),("expanded",H/"expanded"),("native_roles",H/"native_roles")):
        result[name]={ds:check(root,ds) for ds in ("sparc","cosql")}
    write(H/"audit.json",result)
