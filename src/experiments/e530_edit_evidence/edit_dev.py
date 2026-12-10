"""Check the prespecified extra projection guard on the official Dev archives."""
import json
from pathlib import Path
import sys

from edit import run
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e521_official_receiver"))
from generate521 import official
sys.path.insert(0,str(HERE.parent/"e520_fixed_receiver"))
from score_dev520 import dev

def main(ds):
    data=json.loads((HERE.parent/f"e273_select_train/cache_dev_e335ng_{ds[0]}.json").read_text())
    labels=json.loads((HERE/f"dev_scores/paired_dev_{ds}.json").read_text())
    archived={d['did']:d['turns'] for d in official(ds)}
    rows=[]
    assert len(data)==len(labels)
    for r,view in zip(data,labels):
        did,tid=r["did"],r["tid"]
        assert (did,tid,r["db"])==(view["did"],view["tid"],view["db"])
        pool=archived[did][tid]["arms"]["independent"]["chains"]
        sql=lambda k:pool[k]["pred_sql"] or ""
        rows.append(dict(r,arms={
            "native3":dict(chosen=view["sql"]["control"],slots=[sql(k) for k in (0,5,6)],
                           ts=view["labels"]["control"]["ts"],ok=view["coverage"]["control"]),
            "native4":dict(slots=[sql(k) for k in (0,2,5,6)],ok=view["coverage"]["pulse"])}))
    def grade(row,sql):
        fixture=dev.REPO/"data/sparc/database-testsuite"/row["db"]/(row["db"]+".sqlite")
        return bool(dev.bounded_execution_match(str(fixture),sql,row["gold"],False,False,False))
    result=run(ds,rows,grade,same_output=True)
    (HERE/f"dev_guarded_{ds}.json").write_text(json.dumps(result,indent=2))
    print(ds,result["counts"],result["types"],flush=True)
    exchanged=run(ds,rows,grade,same_output=True,peer_projection=True)
    (HERE/f"dev_peer_{ds}.json").write_text(json.dumps(exchanged,indent=2))
    print(ds,"peer_projection",exchanged["counts"],flush=True)

if __name__=="__main__":
    for ds in ("sparc","cosql"):
        main(ds)
