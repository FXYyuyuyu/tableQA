"""Check the online motivating example and the denominators independently."""
from audit import H,read,parts,edits
d="cosql"
r=[r for r in read(H.parent/"e523_compact_roster"/"rows_online_cosql.json") if r["did"]=="48"]
tr=read(H.parent/"e523_compact_roster"/"cosql"/"48.json")
a=r[1]["arms"]["own"]
cor=r[1]["arms"]["targeted"]
assert not a["label"]["ts"] and cor["label"]["ts"]
assert not r[0]["arms"]["own"]["ok"][1]
assert tr[1]["targeted"][2]["source"]==1 and not tr[2]["targeted"][2]["borrowed"]
role=("group","member.country")
assert role in parts(d,r[1]["db"],tr[0]["own"][1]["sql"])[2]
assert any(role in kept and "COUNT(*)" not in sql.split("FROM")[0] for sql,_,kept in edits(d,dict(r[1],sql=a["chosen"])))
for d in ("sparc","cosql"):
    for roster in ("P157","P167"):
        c=read(H/f"results_{d}_{roster}.json")
        g=read(H.parent/"e523_compact_roster"/f"gates_{d}.json")[roster]
        assert c["groups"]["gate_first"]["rows"]==g["targeted_first_error"]
        assert c["groups"]["first_follow"]["wrong"]==g["first_error"]
print("Online role witness and gate denominators verified.")
