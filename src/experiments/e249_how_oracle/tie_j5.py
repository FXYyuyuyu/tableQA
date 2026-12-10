#!/usr/bin/env python3
"""e249 J5:结果投票平票时用成分级共识破平(替代"取槽位靠前")。平票轮 = 最大执行簇有 ≥2 个并列。
破平规则:T-P 并列簇中,其投影在全部 8 候选里得票最多者;T-T 同理用表集合;T-PT 先投影后表集合;仍平则槽位靠前。
报:平票轮数、各规则在平票轮上的正确率与对现规则 赢/输。用法:tie_j5.py train|dev"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e248_ops_check', 'src/experiments/e249_how_oracle']
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
sys.argv = sys.argv[:1] + [SPLIT]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR, opdiff as O, proj_j5 as PJ
T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in PJ.POOL]
keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); n = len(keys)
OK = json.load(open(PJ.OKF)); ok = {(c, k): OK[c * n + q] for c in range(8) for q, k in enumerate(keys)}
tab = lambda s: (lambda c: frozenset(c['tabs']) if c else None)(O.comp(s))
st = Counter()
for k in keys:
    db = T[0][k]['db_id']; grp = {}
    for c in range(8):
        s = SR.sig(T[c][k]['pred_sql'] or '', db, 'sparc')
        if s is not None: grp.setdefault(s, []).append(c)
    if not grp: continue
    mx = max(len(v) for v in grp.values()); tied = [v for v in grp.values() if len(v) == mx]
    if len(tied) < 2: continue
    P = [PJ.proj(T[c][k]['pred_sql']) for c in range(8)]; TB = [tab(T[c][k]['pred_sql']) for c in range(8)]
    pc = Counter(p for p in P if p is not None); tc = Counter(t for t in TB if t is not None)
    base = min(tied, key=lambda v: min(v))
    def pick(score):
        return max(tied, key=lambda v: (score(v), -min(v)))
    R = {'现规则(槽位)': base,
         'T-P 投影共识': pick(lambda v: max(pc[P[c]] for c in v if P[c] is not None) if any(P[c] is not None for c in v) else 0),
         'T-T 表集合共识': pick(lambda v: max(tc[TB[c]] for c in v if TB[c] is not None) if any(TB[c] is not None for c in v) else 0),
         'T-PT 投影后表集合': pick(lambda v: (max((pc[P[c]] for c in v if P[c] is not None), default=0), max((tc[TB[c]] for c in v if TB[c] is not None), default=0)))}
    st['n'] += 1; st['有正解簇'] += any(ok[(v[0], k)] for v in tied)
    for nm, v in R.items():
        st[nm] += ok[(min(v), k)]
        st[nm, '赢'] += ok[(min(v), k)] and not ok[(min(base), k)]; st[nm, '输'] += ok[(min(base), k)] and not ok[(min(v), k)]
print(f'== {SPLIT}:平票轮 {st["n"]}(并列簇里有正解 {st["有正解簇"]})')
for nm in ('现规则(槽位)', 'T-P 投影共识', 'T-T 表集合共识', 'T-PT 投影后表集合'):
    print(f'   {nm:<14} 平票轮正确 {st[nm]:>3}  对现规则 赢/输 {st[nm, "赢"]}/{st[nm, "输"]}')
