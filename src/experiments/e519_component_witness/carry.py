"""Compare independently corroborated predicate carry with a public-history control."""
import json
import re
import sys
from functools import lru_cache

from run import EXPS, HERE, baseline, compare, exp, fragments, sources, sqlglot

REFERENCE = re.compile(r"\b(?:these|those|them|their|among|the same|of the above)\b", re.I)
RESET = re.compile(r"\b(?:instead|ignore|without|regardless|except|not|any|other than|or)\b", re.I)
ARMS = ("public", "public_peer", "public_or_peer")
OPS = (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE)


@lru_cache(10000)
def decompose(ds, db, sql):
    p = fragments(ds, db, sql)
    if p is None:
        return None, {}
    key = (*p[:1], *p[2:])
    atoms = {}
    for clause in p[1]:
        tree = sqlglot.parse_one(clause, read="sqlite")
        if not isinstance(tree, OPS):
            continue
        col, val = tree.this, tree.expression
        if isinstance(col, exp.Column) and isinstance(val, exp.Literal):
            atoms[clause] = (col.sql(dialect="sqlite").lower(), str(val.this))
    return key, atoms


def grounded(atoms, history):
    return {
        clause for clause, (_,literal) in atoms.items()
        if literal and re.search(r"(?<!\w)" + re.escape(literal) + r"(?!\w)", history, re.I)
    }


def carry(ds, split):
    features = json.loads((EXPS / "e498_shared_selector" / f"features_{split}_{ds}.json").read_text())
    _, base, pool, meta = sources(ds, split)
    slots = list(baseline.base_slots(ds, split, features))
    output, events = [], []
    for i, (f,b,p,m,k) in enumerate(zip(features,base,pool,meta,slots)):
        pred = b["sql"] if k is None else p["sqls"][k]
        incumbent = bool(f["base"] if k is None else f["flags"][k])
        row = dict(did=b["did"],tid=b["tid"],base=incumbent,**dict.fromkeys(ARMS,incumbent))
        if not b["tid"]:
            words = []
            history = dict.fromkeys(ARMS,pred)
        else:
            db, question = b["db"], m["q"]
            updates = dict.fromkeys(ARMS,pred)
            inc_key, inc_atoms = decompose(ds,db,pred) if pred else (None,{})
            if inc_key is not None and REFERENCE.search(question) and not RESET.search(question):
                prior_peer = {}
                for group in features[i-1]["g"]:
                    for j in group["slots"]:
                        _, atoms = decompose(ds,db,pool[i-1]["sqls"][j])
                        for clause in grounded(atoms," ".join(words)):
                            prior_peer.setdefault(clause,set()).add(group["slots"][0])
                # Retain only strict conjunct additions on the same SQL scaffold.
                choices = {}
                base_parts = fragments(ds,db,pred)
                for group in f["g"]:
                    for j in group["slots"]:
                        sql = p["sqls"][j]
                        key, atoms = decompose(ds,db,sql)
                        if key != inc_key:
                            continue
                        old = set(base_parts[1])
                        new = set(fragments(ds,db,sql)[1])
                        extra = new-old
                        if not extra or not old <= new or not extra <= grounded(atoms," ".join(words)):
                            continue
                        # A different new predicate for the same column indicates an override.
                        if {col for col,_ in inc_atoms.values()} & {atoms[clause][0] for clause in extra}:
                            continue
                        choices[j] = (extra,group["slots"][0])
                for arm in ARMS:
                    anchor = history[arm]
                    _, atoms = decompose(ds,db,anchor) if anchor else (None,{})
                    public = grounded(atoms," ".join(words))
                    peer = {c for c,groups in prior_peer.items() if len(groups)>=2}
                    allowed = {"public":public,"public_peer":public & peer,"public_or_peer":public | peer}[arm]
                    candidates = {j:g for j,(extra,g) in choices.items() if extra<=allowed}
                    if candidates and len(set(candidates.values()))==1:
                        j = min(candidates)
                        updates[arm] = p["sqls"][j]
                        row[arm] = bool(f["flags"][j])
                        events.append(dict(i=i,did=b["did"],tid=b["tid"],arm=arm,slot=j,
                                           extra=sorted(choices[j][0]),before=incumbent,after=row[arm]))
            history = updates
        words.append(m["q"])
        output.append(row)
    contrasts = [("base",a) for a in ARMS]+[("public",a) for a in ARMS[1:]]
    result = {f"{b}-{a}":compare(output,a,b) for a,b in contrasts}
    (HERE / f"carry_{split}_{ds}.json").write_text(json.dumps(dict(report=result,events=events),indent=2))
    print(ds,split,result,len(events),flush=True)


if __name__=="__main__":
    carry(*sys.argv[1:])
