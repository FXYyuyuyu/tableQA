"""从 coverage.py 抽出的 pool_pick(同一份定义,供 decomp_gold.py 复用)。"""
from collections import defaultdict
import dc as DC
E = DC.E


def pool_pick(sqls, rep, db, EX):
    SIG, COL, FRM = [], [], []
    for s in sqls:
        e = EX.get((s, db))
        SIG.append(None if e is None else e['sig']); COL.append(None if e is None else e['cols'])
        FRM.append(float(E.SIGN @ E.form(s)))
    g = defaultdict(list)
    for i, s in enumerate(SIG):
        if s is not None: g[s].append(i)
    out = []
    for s in sorted(g, key=lambda s: (len(g[s]), -min(g[s])), reverse=True):
        un = [i for i in g[s] if not rep[i]]
        out.append((E.rep_of(un or g[s], COL, FRM), len(g[s])))
    return out


