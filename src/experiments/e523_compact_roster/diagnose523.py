import sys
from collections import Counter,defaultdict
from run523 import H,panel,base,obs,targeted


def diagnosis(ds):
    old=base.H/"native_roles"
    base.relevance=obs.relevance
    reports={}
    for variant,root in (("P732",old),("P157",H),("P167",H/"p6")):
        if variant=="P732":
            scored=base.read(old/f"scored_{ds}.json")
        else:
            scored=base.read(root/f"rows_online_{ds}.json")
        labels={(r["did"],r["tid"]):r["arms"]["own"] for r in scored}
        cnt=Counter()
        for did,rows in panel(ds):
            hist=base.read(root/ds/f"{did}.json")
            prefix=True
            for tid in range(1,len(rows)):
                last=labels[did,tid-1]; flags=last["ok"]
                prefix=prefix and (last["ts"] if "ts" in last else last["label"]["ts"])
                now=labels[did,tid]["own"] if "own" in labels[did,tid] else labels[did,tid]
                lost=not (now["ts"] if "ts" in now else now["label"]["ts"])
                prev=hist[tid-1]["own"]
                cnt['followups']+=1
                if any(flags) and not all(flags):cnt['previous_roles_mixed_correctness']+=1
                if any(x['facts']!=prev[0]['facts'] for x in prev[1:]):cnt['different_fact_lists']+=1
                q=rows[tid]['q'].split('|')[-1].strip()
                for g,route in (("strict",base.route),("targeted",targeted)):
                    edges=route(prev,q)
                    if not edges:continue
                    cnt[g+'_turns']+=1
                    cnt[g+'_first_error_opportunities']+=int(prefix and lost)
                    cnt[g+'_edges']+=len(edges)
                    cnt[g+'_previous_donor_correct_receiver_wrong']+=sum(flags[src] and not flags[k] for k,(src,f) in edges.items())
        reports[variant]=cnt
    return reports


def paired(ds,root):
    rows=base.read(root/f"rows_online_{ds}.json")
    def diff(a,b):return [sum(x and not y for x,y in zip(a,b)),sum(y and not x for x,y in zip(a,b))]
    out={}
    for a,b in (("own","seven"),("strict","own"),("targeted","own"),("targeted","seven")):
        d=defaultdict(list); t=[];c=[];flips=[]
        for r in rows:
            x,y=r["arms"][a],r["arms"][b]
            z=(bool(x["label"]["ts"]),bool(y["label"]["ts"]))
            d[r["did"]].append(z);t.append(z);c.append((any(x["ok"]),any(y["ok"])))
            if z[0]!=z[1]:
                flips.append([r["did"],r["tid"],int(z[0])-int(z[1])])
        im=[tuple(map(all,zip(*v))) for v in d.values()]
        out[a+"-"+b]=dict(qm=diff(*zip(*t)),im=diff(*zip(*im)),coverage=diff(*zip(*c)),flips=flips)
    return out


if __name__=="__main__":
    for ds in ("sparc","cosql"):
        res=dict(routing=diagnosis(ds),paired={k:paired(ds,root) for k,root in (("P157",H),("P167",H/"p6"))})
        base.write(H/f"diagnosis_{ds}.json",res)
        print(ds,res)
