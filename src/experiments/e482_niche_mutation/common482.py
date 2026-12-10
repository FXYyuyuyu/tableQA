"""Shared inputs and gold-free execution routing."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(EXPS/'e480_evidence_arbitration'))
from common480 import DATASETS, chains, execute, groups, read, snapshots, sqls, write
from common479 import mirror

CORE = (1, 2, 3, 4, 5)
RECEIVERS = (0, 6)


def empty_lead(ds, db, pool, core):
    ranked = groups(ds,db,pool,core)
    return bool(ranked and execute(ds,db,pool[ranked[0][0]])[0] == 'empty')


def niche(ds, db, pool, anchor=None):
    ranked = groups(ds,db,pool)
    if not ranked or len(ranked[0]) < 4 or execute(ds,db,pool[ranked[0][0]])[0] != 'ok':
        return None
    winner = ranked[0]
    donor = pool[winner[0]]
    if anchor and execute(ds,db,anchor)[1] == execute(ds,db,donor)[1]:
        donor = anchor
    protected = set(winner)
    for g in ranked[1:]:
        if len(g) >= 2 and execute(ds,db,pool[g[0]])[0] == 'ok':
            protected.update(g)
    reset = [k for k,s in enumerate(pool) if k not in protected and execute(ds,db,s)[0] != 'unknown']
    if len(winner)+len(reset) < 5:
        mutations = []
    else:
        # Prefer receivers, then redundant winners. Keep two distinct sources and
        # at least two old winning slots available as native diversity insurance.
        mutations = (reset + list(reversed(winner)))[:2]
    if not reset and not mutations:
        return None
    return dict(donor=donor, winner=winner, protected=sorted(protected), reset=reset, mutation=mutations)


def make_empty_plan(ds):
    plan=[]
    for d in snapshots(ds):
        final = d['turns'][-1]
        tid,db = final['tid'],d['db']
        pool = sqls(chains(final))
        if tid and empty_lead(ds,db,pool,CORE):
            plan.append(dict(did=d['did'],db=db,tid=tid,full_empty=empty_lead(ds,db,pool,range(7))))
    assert len(plan) == {'sparc':20,'cosql':25}[ds],(ds,len(plan))
    write(HERE/f'empty_plan_{ds}.json',plan)
    return plan
